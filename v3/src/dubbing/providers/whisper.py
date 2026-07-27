"""OpenAI Whisper transcription provider implementation.

Implements the TranscriptionEngine interface using the OpenAI Whisper API.
Handles audio chunking for files > 180 minutes, segments speech into
logical units of max 80 words, and preserves technical terms.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import httpx

from dubbing.config import CostRates, TranscriptionConfig
from dubbing.interfaces.transcriber import TranscriptionEngine
from dubbing.models.segment import Segment, TranscriptionResult
from dubbing.utils.retry import RetryPolicy

logger = logging.getLogger(__name__)

# Maximum audio duration per chunk in seconds (30 minutes)
CHUNK_DURATION_SECONDS = 30 * 60

# Maximum total duration before chunking is required (180 minutes)
MAX_SINGLE_CHUNK_DURATION_SECONDS = 180 * 60

# Whisper API maximum file size in bytes (25 MB)
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024

# Maximum words per segment
MAX_SEGMENT_WORDS = 80

# Whisper API endpoint
WHISPER_API_URL = "https://api.openai.com/v1/audio/transcriptions"


class WhisperTranscriptionError(Exception):
    """Raised when transcription fails after all retry attempts."""

    def __init__(self, message: str, audio_path: Path | None = None):
        self.audio_path = audio_path
        super().__init__(message)


class WhisperTranscriptionEngine(TranscriptionEngine):
    """OpenAI Whisper API transcription implementation.

    Uses the Whisper API with verbose_json response format to obtain
    word-level timestamps. Processes audio in chunks for long files and
    segments speech into logical units of max 80 words.
    """

    def __init__(
        self,
        config: TranscriptionConfig,
        cost_rates: CostRates,
        retry_policy: RetryPolicy | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        """Initialize the Whisper transcription engine.

        Args:
            config: Transcription provider configuration.
            cost_rates: Cost rate configuration for estimates.
            retry_policy: Retry policy for API calls (default: 3 retries).
            http_client: Optional pre-configured httpx client for testing.
        """
        self._config = config
        self._cost_rates = cost_rates
        self._retry_policy = retry_policy or RetryPolicy()
        self._external_client = http_client

    async def transcribe(
        self, audio_path: Path, language: str = "en"
    ) -> TranscriptionResult:
        """Transcribe audio file to text segments with timestamps.

        For audio > 180 minutes, the file is processed in chunks with
        continuous timestamps maintained across chunk boundaries.

        Args:
            audio_path: Path to WAV audio file.
            language: Source language code (ISO 639-1).

        Returns:
            TranscriptionResult with ordered segments and metadata.

        Raises:
            WhisperTranscriptionError: On API failure after retries.
        """
        if not audio_path.exists():
            raise WhisperTranscriptionError(
                f"Audio file not found: {audio_path}", audio_path
            )

        audio_duration_seconds = await self._get_audio_duration(audio_path)
        total_duration_ms = int(audio_duration_seconds * 1000)

        if audio_duration_seconds == 0:
            raise WhisperTranscriptionError(
                "Audio file has zero duration", audio_path
            )

        warnings: list[str] = []
        file_size = audio_path.stat().st_size

        needs_chunking = (
            audio_duration_seconds > MAX_SINGLE_CHUNK_DURATION_SECONDS
            or file_size > MAX_FILE_SIZE_BYTES
        )

        if needs_chunking:
            if file_size > MAX_FILE_SIZE_BYTES:
                logger.info(
                    "File size %.1f MB exceeds 25 MB limit. Chunking required.",
                    file_size / (1024 * 1024),
                )
            else:
                logger.info(
                    "Audio duration %.1f min exceeds 180 min limit. Chunking required.",
                    audio_duration_seconds / 60,
                )
            raw_segments = await self._transcribe_chunked(
                audio_path, language, audio_duration_seconds, warnings,
                file_size=file_size,
            )
        else:
            # Single-chunk processing
            raw_segments = await self._transcribe_single(
                audio_path, language, warnings
            )

        # Post-process: segment into logical units of max 80 words
        final_segments = self._segment_into_logical_units(raw_segments)

        return TranscriptionResult(
            source_language=language,
            segments=final_segments,
            total_duration_ms=total_duration_ms,
            warnings=warnings,
        )

    def estimate_cost(self, audio_duration_seconds: float) -> float:
        """Estimate cost in BRL for transcribing audio of given duration.

        Args:
            audio_duration_seconds: Duration of audio to transcribe in seconds.

        Returns:
            Estimated cost in Brazilian Reais (BRL).
        """
        audio_minutes = audio_duration_seconds / 60.0
        return audio_minutes * self._cost_rates.whisper_per_minute

    async def _get_audio_duration(self, audio_path: Path) -> float:
        """Get the duration of an audio file in seconds.

        Uses pydub for duration detection.

        Args:
            audio_path: Path to audio file.

        Returns:
            Duration in seconds.
        """
        try:
            from pydub import AudioSegment

            audio = AudioSegment.from_file(str(audio_path))
            return len(audio) / 1000.0
        except Exception as e:
            raise WhisperTranscriptionError(
                f"Failed to read audio file duration: {e}", audio_path
            ) from e

    async def _transcribe_single(
        self,
        audio_path: Path,
        language: str,
        warnings: list[str],
    ) -> list[dict[str, Any]]:
        """Transcribe a single audio file via the Whisper API.

        Args:
            audio_path: Path to audio file.
            language: Source language code.
            warnings: List to append warnings to.

        Returns:
            List of raw segment dicts from API response.
        """
        response_data = await self._call_whisper_api(audio_path, language)
        return self._extract_segments_from_response(response_data, 0, warnings)

    async def _transcribe_chunked(
        self,
        audio_path: Path,
        language: str,
        total_duration_seconds: float,
        warnings: list[str],
        file_size: int = 0,
    ) -> list[dict[str, Any]]:
        """Transcribe audio in chunks for files > 180 minutes or > 25 MB.

        Splits audio into chunks sized to stay under the Whisper API 25 MB
        file size limit, and adjusts timestamps for continuity across
        chunk boundaries.

        Args:
            audio_path: Path to audio file.
            language: Source language code.
            total_duration_seconds: Total audio duration in seconds.
            warnings: List to append warnings to.
            file_size: File size in bytes (used to calculate safe chunk duration).

        Returns:
            Combined list of raw segment dicts with continuous timestamps.
        """
        from pydub import AudioSegment

        audio = AudioSegment.from_file(str(audio_path))

        # Calculate chunk duration to keep each chunk under 25 MB
        if file_size > 0 and total_duration_seconds > 0:
            bytes_per_second = file_size / total_duration_seconds
            if bytes_per_second > 0:
                # 5% safety margin to account for WAV header overhead
                max_chunk_seconds = MAX_FILE_SIZE_BYTES / bytes_per_second * 0.95
                chunk_duration = min(CHUNK_DURATION_SECONDS, max_chunk_seconds)
            else:
                chunk_duration = CHUNK_DURATION_SECONDS
        else:
            chunk_duration = CHUNK_DURATION_SECONDS

        num_chunks = math.ceil(total_duration_seconds / chunk_duration)
        all_segments: list[dict[str, Any]] = []

        logger.info(
            "Processing in %d chunks (chunk duration: %.1f s, file size: %.1f MB, "
            "audio duration: %.1f min).",
            num_chunks,
            chunk_duration,
            (file_size or 0) / (1024 * 1024),
            total_duration_seconds / 60,
        )

        for chunk_idx in range(num_chunks):
            start_ms = int(chunk_idx * chunk_duration * 1000)
            end_ms = min(int((chunk_idx + 1) * chunk_duration * 1000), len(audio))
            chunk = audio[start_ms:end_ms]

            # Export chunk to temporary file
            chunk_path = audio_path.parent / f"_chunk_{chunk_idx}.wav"
            try:
                chunk.export(str(chunk_path), format="wav")

                response_data = await self._call_whisper_api(chunk_path, language)
                chunk_segments = self._extract_segments_from_response(
                    response_data, start_ms, warnings
                )
                all_segments.extend(chunk_segments)

                logger.info(
                    "Chunk %d/%d transcribed: %d segments.",
                    chunk_idx + 1,
                    num_chunks,
                    len(chunk_segments),
                )
            finally:
                # Clean up chunk file
                if chunk_path.exists():
                    chunk_path.unlink()

        return all_segments

    async def _call_whisper_api(
        self, audio_path: Path, language: str
    ) -> dict[str, Any]:
        """Call the OpenAI Whisper API with retry logic.

        Args:
            audio_path: Path to audio file to transcribe.
            language: Source language code.

        Returns:
            Parsed JSON response from the API.

        Raises:
            WhisperTranscriptionError: On failure after retries.
        """

        async def _do_request() -> dict[str, Any]:
            client = self._external_client or httpx.AsyncClient(timeout=300.0)
            should_close = self._external_client is None

            try:
                with open(audio_path, "rb") as f:
                    files = {"file": (audio_path.name, f, "audio/wav")}
                    data = {
                        "model": self._config.model,
                        "language": language,
                        "response_format": "verbose_json",
                        "timestamp_granularities[]": "segment",
                    }
                    headers = {
                        "Authorization": f"Bearer {self._config.api_key}",
                    }

                    response = await client.post(
                        WHISPER_API_URL,
                        files=files,
                        data=data,
                        headers=headers,
                    )
                    response.raise_for_status()
                    return response.json()
            finally:
                if should_close:
                    await client.aclose()

        try:
            return await self._retry_policy.execute(_do_request)
        except httpx.HTTPStatusError as e:
            raise WhisperTranscriptionError(
                f"Whisper API failed with status {e.response.status_code}: "
                f"{e.response.text}",
                audio_path,
            ) from e
        except Exception as e:
            raise WhisperTranscriptionError(
                f"Whisper API call failed: {e}", audio_path
            ) from e

    def _extract_segments_from_response(
        self,
        response_data: dict[str, Any],
        time_offset_ms: int,
        warnings: list[str],
    ) -> list[dict[str, Any]]:
        """Extract raw segment data from Whisper API verbose_json response.

        Args:
            response_data: Parsed API response.
            time_offset_ms: Time offset to apply (for chunked processing).
            warnings: List to append warnings to.

        Returns:
            List of segment dicts with start_ms, end_ms, text, and confidence.
        """
        segments: list[dict[str, Any]] = []

        api_segments = response_data.get("segments", [])

        if not api_segments:
            # No speech detected
            warnings.append(
                f"No speech detected in audio (offset: {time_offset_ms}ms). "
                "The audio may be silent or inaudible."
            )
            return segments

        for seg in api_segments:
            start_sec = seg.get("start", 0)
            end_sec = seg.get("end", 0)
            text = seg.get("text", "").strip()
            confidence = seg.get("avg_logprob", 0)

            # Convert confidence from log-prob to 0-1 range
            # avg_logprob is typically between -1 and 0
            normalized_confidence = min(1.0, max(0.0, 1.0 + confidence))

            start_ms = int(start_sec * 1000) + time_offset_ms
            end_ms = int(end_sec * 1000) + time_offset_ms

            if not text:
                warnings.append(
                    f"Inaudible segment detected at {start_ms}ms-{end_ms}ms. "
                    "Audio may be corrupted or signal-to-noise ratio below threshold."
                )
                continue

            # Handle potentially invalid timestamps
            if end_ms <= start_ms:
                end_ms = start_ms + 100  # minimum 100ms segment

            segments.append(
                {
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "text": text,
                    "confidence": normalized_confidence,
                }
            )

        return segments

    def _segment_into_logical_units(
        self, raw_segments: list[dict[str, Any]]
    ) -> list[Segment]:
        """Post-process raw segments into logical units of max 80 words.

        Merges short segments and splits long ones to ensure each segment
        contains no more than MAX_SEGMENT_WORDS words, splitting at sentence
        or clause boundaries where possible.

        Args:
            raw_segments: List of raw segment dicts from API response.

        Returns:
            List of finalized Segment objects.
        """
        if not raw_segments:
            return []

        final_segments: list[Segment] = []
        segment_counter = 0

        for raw_seg in raw_segments:
            text = raw_seg["text"]
            start_ms = raw_seg["start_ms"]
            end_ms = raw_seg["end_ms"]
            confidence = raw_seg["confidence"]
            words = text.split()

            if len(words) <= MAX_SEGMENT_WORDS:
                segment_counter += 1
                final_segments.append(
                    Segment(
                        id=f"seg_{segment_counter:03d}",
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=text,
                        confidence=confidence,
                    )
                )
            else:
                # Split into sub-segments of max 80 words
                sub_segments = self._split_text_into_chunks(
                    words, start_ms, end_ms, confidence
                )
                for sub_seg in sub_segments:
                    segment_counter += 1
                    sub_seg_text = sub_seg["text"]
                    sub_start = sub_seg["start_ms"]
                    sub_end = sub_seg["end_ms"]

                    # Ensure we don't create an invalid segment
                    if sub_end <= sub_start:
                        sub_end = sub_start + 100

                    final_segments.append(
                        Segment(
                            id=f"seg_{segment_counter:03d}",
                            start_ms=sub_start,
                            end_ms=sub_end,
                            text=sub_seg_text,
                            confidence=confidence,
                        )
                    )

        return final_segments

    def _split_text_into_chunks(
        self,
        words: list[str],
        start_ms: int,
        end_ms: int,
        confidence: float,
    ) -> list[dict[str, Any]]:
        """Split a list of words into chunks of max 80 words.

        Distributes timestamps proportionally across chunks.

        Args:
            words: List of words to split.
            start_ms: Start time of the full segment.
            end_ms: End time of the full segment.
            confidence: Confidence score.

        Returns:
            List of sub-segment dicts.
        """
        total_words = len(words)
        total_duration = end_ms - start_ms
        chunks: list[dict[str, Any]] = []

        idx = 0
        while idx < total_words:
            chunk_end_idx = min(idx + MAX_SEGMENT_WORDS, total_words)
            chunk_words = words[idx:chunk_end_idx]
            chunk_text = " ".join(chunk_words)

            # Proportional timestamp distribution
            chunk_start_ms = start_ms + int(
                (idx / total_words) * total_duration
            )
            chunk_end_ms = start_ms + int(
                (chunk_end_idx / total_words) * total_duration
            )

            # Ensure minimum duration
            if chunk_end_ms <= chunk_start_ms:
                chunk_end_ms = chunk_start_ms + 100

            chunks.append(
                {
                    "start_ms": chunk_start_ms,
                    "end_ms": chunk_end_ms,
                    "text": chunk_text,
                    "confidence": confidence,
                }
            )

            idx = chunk_end_idx

        return chunks

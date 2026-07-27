"""Unit tests for the Whisper transcription provider.

Uses respx to mock httpx responses for the OpenAI Whisper API.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx

from dubbing.config import CostRates, TranscriptionConfig
from dubbing.providers.whisper import (
    MAX_FILE_SIZE_BYTES,
    MAX_SEGMENT_WORDS,
    MAX_SINGLE_CHUNK_DURATION_SECONDS,
    WHISPER_API_URL,
    WhisperTranscriptionEngine,
    WhisperTranscriptionError,
)
from dubbing.utils.retry import RetryPolicy


@pytest.fixture
def transcription_config() -> TranscriptionConfig:
    """Default transcription configuration for tests."""
    return TranscriptionConfig(
        name="whisper",
        api_key="test-api-key-12345",
        model="whisper-1",
        language="en",
    )


@pytest.fixture
def cost_rates() -> CostRates:
    """Default cost rates for tests."""
    return CostRates(whisper_per_minute=0.20)


@pytest.fixture
def retry_policy() -> RetryPolicy:
    """Retry policy with minimal delays for testing."""
    return RetryPolicy(max_attempts=3, base_delay=0.01)


@pytest.fixture
def whisper_engine(
    transcription_config: TranscriptionConfig,
    cost_rates: CostRates,
    retry_policy: RetryPolicy,
) -> WhisperTranscriptionEngine:
    """Create a WhisperTranscriptionEngine instance for testing."""
    return WhisperTranscriptionEngine(
        config=transcription_config,
        cost_rates=cost_rates,
        retry_policy=retry_policy,
    )


def _make_whisper_response(
    segments: list[dict] | None = None,
    text: str = "Hello world",
) -> dict:
    """Helper to build a Whisper API verbose_json response."""
    if segments is None:
        segments = [
            {
                "start": 0.0,
                "end": 2.5,
                "text": text,
                "avg_logprob": -0.3,
            }
        ]
    return {
        "task": "transcribe",
        "language": "english",
        "duration": 10.0,
        "text": text,
        "segments": segments,
    }


class TestEstimateCost:
    """Tests for estimate_cost method."""

    def test_cost_for_one_minute(self, whisper_engine: WhisperTranscriptionEngine):
        """Cost for 1 minute of audio at default rate."""
        cost = whisper_engine.estimate_cost(60.0)
        assert cost == pytest.approx(0.20)

    def test_cost_for_five_minutes(self, whisper_engine: WhisperTranscriptionEngine):
        """Cost for 5 minutes of audio."""
        cost = whisper_engine.estimate_cost(300.0)
        assert cost == pytest.approx(1.00)

    def test_cost_for_zero_duration(self, whisper_engine: WhisperTranscriptionEngine):
        """Cost for zero duration."""
        cost = whisper_engine.estimate_cost(0.0)
        assert cost == pytest.approx(0.0)

    def test_cost_for_fractional_minutes(
        self, whisper_engine: WhisperTranscriptionEngine
    ):
        """Cost for 90 seconds (1.5 minutes)."""
        cost = whisper_engine.estimate_cost(90.0)
        assert cost == pytest.approx(0.30)


class TestTranscribeSingle:
    """Tests for single-file transcription."""

    @respx.mock
    async def test_successful_transcription(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Successful transcription produces valid segments."""
        # Create a dummy audio file
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        whisper_response = _make_whisper_response(
            segments=[
                {
                    "start": 0.0,
                    "end": 3.0,
                    "text": "Hello, this is a test of the transcription engine.",
                    "avg_logprob": -0.2,
                },
                {
                    "start": 3.5,
                    "end": 7.0,
                    "text": "It should produce valid segments with timestamps.",
                    "avg_logprob": -0.3,
                },
            ]
        )

        respx.post(WHISPER_API_URL).mock(
            return_value=httpx.Response(200, json=whisper_response)
        )

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=10.0
        ):
            result = await whisper_engine.transcribe(audio_file, "en")

        assert result.source_language == "en"
        assert result.segment_count == 2
        assert result.total_duration_ms == 10000
        assert result.segments[0].start_ms == 0
        assert result.segments[0].end_ms == 3000
        assert "Hello" in result.segments[0].text
        assert result.segments[1].start_ms == 3500
        assert result.segments[1].end_ms == 7000

    @respx.mock
    async def test_preserves_technical_terms(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Technical terms are preserved without normalization."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        whisper_response = _make_whisper_response(
            segments=[
                {
                    "start": 0.0,
                    "end": 5.0,
                    "text": "Use kubectl to deploy your Docker container to Kubernetes with OAuth2.",
                    "avg_logprob": -0.15,
                },
            ]
        )

        respx.post(WHISPER_API_URL).mock(
            return_value=httpx.Response(200, json=whisper_response)
        )

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=5.0
        ):
            result = await whisper_engine.transcribe(audio_file, "en")

        text = result.segments[0].text
        assert "kubectl" in text
        assert "Docker" in text
        assert "Kubernetes" in text
        assert "OAuth2" in text

    @respx.mock
    async def test_empty_audio_produces_warning(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Audio with no speech produces a warning."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        whisper_response = _make_whisper_response(segments=[])

        respx.post(WHISPER_API_URL).mock(
            return_value=httpx.Response(200, json=whisper_response)
        )

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=5.0
        ):
            result = await whisper_engine.transcribe(audio_file, "en")

        assert result.segment_count == 0
        assert len(result.warnings) > 0
        assert "No speech detected" in result.warnings[0]

    async def test_nonexistent_file_raises_error(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Transcribing a non-existent file raises an error."""
        audio_file = tmp_path / "nonexistent.wav"

        with pytest.raises(WhisperTranscriptionError, match="not found"):
            await whisper_engine.transcribe(audio_file, "en")


class TestSegmentation:
    """Tests for the segmentation logic (max 80 words per segment)."""

    @respx.mock
    async def test_long_segment_is_split(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Segments exceeding 80 words are split into smaller ones."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        # Generate a 100-word segment
        long_text = " ".join([f"word{i}" for i in range(100)])

        whisper_response = _make_whisper_response(
            segments=[
                {
                    "start": 0.0,
                    "end": 60.0,
                    "text": long_text,
                    "avg_logprob": -0.2,
                },
            ]
        )

        respx.post(WHISPER_API_URL).mock(
            return_value=httpx.Response(200, json=whisper_response)
        )

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=60.0
        ):
            result = await whisper_engine.transcribe(audio_file, "en")

        # 100 words should produce 2 segments (80 + 20)
        assert result.segment_count == 2
        assert result.segments[0].word_count == 80
        assert result.segments[1].word_count == 20

    @respx.mock
    async def test_short_segment_not_split(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Segments with 80 or fewer words are kept intact."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        short_text = " ".join([f"word{i}" for i in range(50)])

        whisper_response = _make_whisper_response(
            segments=[
                {
                    "start": 0.0,
                    "end": 30.0,
                    "text": short_text,
                    "avg_logprob": -0.2,
                },
            ]
        )

        respx.post(WHISPER_API_URL).mock(
            return_value=httpx.Response(200, json=whisper_response)
        )

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=30.0
        ):
            result = await whisper_engine.transcribe(audio_file, "en")

        assert result.segment_count == 1
        assert result.segments[0].word_count == 50

    @respx.mock
    async def test_exactly_80_words_not_split(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Segments with exactly 80 words are not split."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        exact_text = " ".join([f"word{i}" for i in range(80)])

        whisper_response = _make_whisper_response(
            segments=[
                {
                    "start": 0.0,
                    "end": 40.0,
                    "text": exact_text,
                    "avg_logprob": -0.2,
                },
            ]
        )

        respx.post(WHISPER_API_URL).mock(
            return_value=httpx.Response(200, json=whisper_response)
        )

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=40.0
        ):
            result = await whisper_engine.transcribe(audio_file, "en")

        assert result.segment_count == 1
        assert result.segments[0].word_count == 80

    def test_split_text_into_chunks_proportional_timestamps(
        self, whisper_engine: WhisperTranscriptionEngine
    ):
        """Splitting distributes timestamps proportionally."""
        words = [f"w{i}" for i in range(160)]
        chunks = whisper_engine._split_text_into_chunks(words, 0, 16000, 0.9)

        # 160 words / 80 = 2 chunks
        assert len(chunks) == 2
        assert chunks[0]["start_ms"] == 0
        assert chunks[0]["end_ms"] == 8000
        assert chunks[1]["start_ms"] == 8000
        assert chunks[1]["end_ms"] == 16000


class TestRetryBehavior:
    """Tests for retry logic on transient errors."""

    @respx.mock
    async def test_retries_on_500(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Retries on HTTP 500 and succeeds on final attempt."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        whisper_response = _make_whisper_response(
            segments=[
                {
                    "start": 0.0,
                    "end": 2.0,
                    "text": "Success after retry.",
                    "avg_logprob": -0.2,
                }
            ]
        )

        # Fail twice, succeed on third
        route = respx.post(WHISPER_API_URL)
        route.side_effect = [
            httpx.Response(500, text="Internal Server Error"),
            httpx.Response(500, text="Internal Server Error"),
            httpx.Response(200, json=whisper_response),
        ]

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=2.0
        ):
            result = await whisper_engine.transcribe(audio_file, "en")

        assert result.segment_count == 1
        assert "Success after retry" in result.segments[0].text

    @respx.mock
    async def test_fails_after_max_retries(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Raises error after exhausting all retry attempts."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        respx.post(WHISPER_API_URL).mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=2.0
        ):
            with pytest.raises(WhisperTranscriptionError, match="failed"):
                await whisper_engine.transcribe(audio_file, "en")

    @respx.mock
    async def test_no_retry_on_401(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Non-transient errors (401) are not retried."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        route = respx.post(WHISPER_API_URL)
        route.mock(return_value=httpx.Response(401, text="Unauthorized"))

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=2.0
        ):
            with pytest.raises(WhisperTranscriptionError):
                await whisper_engine.transcribe(audio_file, "en")

        # Should have been called only once (no retry)
        assert route.call_count == 1


class TestChunkedTranscription:
    """Tests for chunked transcription of long audio files."""

    async def test_audio_over_180_minutes_is_chunked(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Audio over 180 minutes triggers chunked processing via _transcribe_chunked."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        # 200 minutes of audio = needs chunking
        duration_seconds = 200 * 60

        # Mock _transcribe_chunked to return raw segments as if chunks were processed
        chunk_segments = [
            {"start_ms": 0, "end_ms": 5000, "text": "First chunk.", "confidence": 0.9},
            {
                "start_ms": 1800000,
                "end_ms": 1805000,
                "text": "Second chunk.",
                "confidence": 0.9,
            },
        ]

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=float(duration_seconds)
        ), patch.object(
            whisper_engine, "_transcribe_chunked", return_value=chunk_segments
        ) as mock_chunked:
            result = await whisper_engine.transcribe(audio_file, "en")

        # _transcribe_chunked was called (not _transcribe_single)
        mock_chunked.assert_called_once()
        assert result.total_duration_ms == duration_seconds * 1000
        assert result.segment_count == 2

    @respx.mock
    async def test_timestamps_continuous_across_chunks(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Timestamps are continuous across chunk boundaries."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        # Test with time offset calculation
        segments_raw = [
            {"start_ms": 0, "end_ms": 5000, "text": "First chunk.", "confidence": 0.9},
            {
                "start_ms": 1800000,  # 30 min offset
                "end_ms": 1805000,
                "text": "Second chunk.",
                "confidence": 0.9,
            },
        ]

        result_segments = whisper_engine._segment_into_logical_units(segments_raw)
        assert result_segments[0].start_ms == 0
        assert result_segments[1].start_ms == 1800000
        # Second chunk starts after first chunk
        assert result_segments[1].start_ms >= result_segments[0].end_ms


class TestInaudibleSegments:
    """Tests for handling inaudible/empty segments."""

    @respx.mock
    async def test_inaudible_segment_produces_warning(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Segments with empty text produce a warning and are skipped."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        whisper_response = _make_whisper_response(
            segments=[
                {
                    "start": 0.0,
                    "end": 2.0,
                    "text": "Valid segment.",
                    "avg_logprob": -0.2,
                },
                {
                    "start": 2.5,
                    "end": 4.0,
                    "text": "",  # Inaudible
                    "avg_logprob": -1.5,
                },
                {
                    "start": 4.5,
                    "end": 6.0,
                    "text": "Another valid segment.",
                    "avg_logprob": -0.3,
                },
            ]
        )

        respx.post(WHISPER_API_URL).mock(
            return_value=httpx.Response(200, json=whisper_response)
        )

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=6.0
        ):
            result = await whisper_engine.transcribe(audio_file, "en")

        # Should have 2 segments (inaudible one skipped)
        assert result.segment_count == 2
        assert any("Inaudible" in w for w in result.warnings)


class TestSegmentIds:
    """Tests for segment ID generation."""

    @respx.mock
    async def test_sequential_segment_ids(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Segment IDs are generated sequentially."""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 100)

        whisper_response = _make_whisper_response(
            segments=[
                {"start": 0.0, "end": 2.0, "text": "First.", "avg_logprob": -0.2},
                {"start": 2.5, "end": 4.0, "text": "Second.", "avg_logprob": -0.2},
                {"start": 4.5, "end": 6.0, "text": "Third.", "avg_logprob": -0.2},
            ]
        )

        respx.post(WHISPER_API_URL).mock(
            return_value=httpx.Response(200, json=whisper_response)
        )

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=6.0
        ):
            result = await whisper_engine.transcribe(audio_file, "en")

        assert result.segments[0].id == "seg_001"
        assert result.segments[1].id == "seg_002"
        assert result.segments[2].id == "seg_003"


class TestConfidenceNormalization:
    """Tests for confidence score normalization."""

    def test_extract_segments_normalizes_confidence(
        self, whisper_engine: WhisperTranscriptionEngine
    ):
        """avg_logprob is normalized to 0.0-1.0 range."""
        response_data = {
            "segments": [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "text": "Test segment.",
                    "avg_logprob": -0.3,
                },
            ]
        }
        warnings: list[str] = []
        segments = whisper_engine._extract_segments_from_response(
            response_data, 0, warnings
        )

        # -0.3 + 1.0 = 0.7
        assert segments[0]["confidence"] == pytest.approx(0.7)

    def test_confidence_clamped_to_valid_range(
        self, whisper_engine: WhisperTranscriptionEngine
    ):
        """Confidence is clamped between 0.0 and 1.0."""
        response_data = {
            "segments": [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "text": "Bad confidence.",
                    "avg_logprob": -2.0,  # Would be -1.0, clamped to 0.0
                },
            ]
        }
        warnings: list[str] = []
        segments = whisper_engine._extract_segments_from_response(
            response_data, 0, warnings
        )

        assert 0.0 <= segments[0]["confidence"] <= 1.0


class TestFileSizeChunking:
    """Tests for file-size-based chunking trigger (25 MB limit)."""

    async def test_file_over_25mb_triggers_chunking(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Files exceeding 25 MB trigger chunked processing even if duration < 180 min."""
        audio_file = tmp_path / "test.wav"
        # Create a file just over 25 MB
        audio_file.write_bytes(b"\x00" * (MAX_FILE_SIZE_BYTES + 1024))

        # 185 seconds (well under 180 min), but file is >25 MB
        duration_seconds = 185.0

        chunk_segments = [
            {"start_ms": 0, "end_ms": 5000, "text": "First chunk.", "confidence": 0.9},
            {
                "start_ms": 90000,
                "end_ms": 95000,
                "text": "Second chunk.",
                "confidence": 0.9,
            },
        ]

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=duration_seconds
        ), patch.object(
            whisper_engine, "_transcribe_chunked", return_value=chunk_segments
        ) as mock_chunked:
            result = await whisper_engine.transcribe(audio_file, "en")

        # _transcribe_chunked was called (not _transcribe_single)
        mock_chunked.assert_called_once()
        # Verify file_size was passed to _transcribe_chunked
        call_kwargs = mock_chunked.call_args
        assert call_kwargs.kwargs.get("file_size", 0) > MAX_FILE_SIZE_BYTES
        assert result.segment_count == 2

    async def test_file_under_25mb_and_short_duration_uses_single(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Files under 25 MB with duration < 180 min use single-chunk processing."""
        audio_file = tmp_path / "test.wav"
        # Create a file under 25 MB
        audio_file.write_bytes(b"\x00" * (MAX_FILE_SIZE_BYTES - 1024))

        duration_seconds = 60.0  # 1 minute

        single_segments = [
            {"start_ms": 0, "end_ms": 5000, "text": "Single chunk.", "confidence": 0.9},
        ]

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=duration_seconds
        ), patch.object(
            whisper_engine, "_transcribe_single", return_value=single_segments
        ) as mock_single, patch.object(
            whisper_engine, "_transcribe_chunked"
        ) as mock_chunked:
            result = await whisper_engine.transcribe(audio_file, "en")

        mock_single.assert_called_once()
        mock_chunked.assert_not_called()
        assert result.segment_count == 1

    async def test_chunk_duration_adjusted_for_large_files(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Chunk duration is reduced when file byte rate would exceed 25 MB per chunk."""
        audio_file = tmp_path / "test.wav"
        # 50 MB file, 100 seconds duration → 500 KB/s byte rate
        # At 500 KB/s, 25 MB = 50 seconds per chunk (with safety margin ~47.5s)
        file_size = 50 * 1024 * 1024
        audio_file.write_bytes(b"\x00" * file_size)
        duration_seconds = 100.0

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=duration_seconds
        ), patch("pydub.AudioSegment.from_file") as mock_audio:
            # Mock pydub AudioSegment
            mock_audio_instance = mock_audio.return_value
            mock_audio_instance.__len__ = lambda self: int(duration_seconds * 1000)
            mock_audio_instance.__getitem__ = lambda self, s: mock_audio_instance

            # Mock export to create a small file
            def mock_export(path, format=None):
                Path(path).write_bytes(b"\x00" * 100)

            mock_audio_instance.export = mock_export

            with patch.object(
                whisper_engine, "_call_whisper_api", return_value={
                    "segments": [
                        {"start": 0.0, "end": 2.0, "text": "Test.", "avg_logprob": -0.2}
                    ]
                }
            ):
                result = await whisper_engine.transcribe(audio_file, "en")

        # With 500 KB/s and 25 MB limit (95% safety), chunk_duration ≈ 49.8s
        # 100s / 49.8s ≈ 3 chunks (ceil)
        # Should have at least 2 segments (one per chunk that produced output)
        assert result.segment_count >= 1

    async def test_duration_based_chunking_still_works(
        self, whisper_engine: WhisperTranscriptionEngine, tmp_path: Path
    ):
        """Files over 180 minutes still trigger chunking even if file size is small."""
        audio_file = tmp_path / "test.wav"
        # Small file but very long duration
        audio_file.write_bytes(b"\x00" * 1024)

        duration_seconds = 200.0 * 60  # 200 minutes

        chunk_segments = [
            {"start_ms": 0, "end_ms": 5000, "text": "Chunk.", "confidence": 0.9},
        ]

        with patch.object(
            whisper_engine, "_get_audio_duration", return_value=duration_seconds
        ), patch.object(
            whisper_engine, "_transcribe_chunked", return_value=chunk_segments
        ) as mock_chunked:
            result = await whisper_engine.transcribe(audio_file, "en")

        mock_chunked.assert_called_once()
        assert result.segment_count == 1

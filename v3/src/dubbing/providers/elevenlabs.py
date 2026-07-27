"""ElevenLabs voice synthesis provider implementation.

Uses ElevenLabs Text-to-Speech API to generate natural pt-BR speech
from translated text segments. Supports male and female voices with
bounded concurrency for parallel API calls.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import httpx

from dubbing.config import CostRates, SynthesisConfig
from dubbing.interfaces.synthesizer import VoiceSynthesizer
from dubbing.models.segment import Segment
from dubbing.utils.retry import RetryPolicy

logger = logging.getLogger(__name__)


class SynthesisError(Exception):
    """Raised when voice synthesis fails after retries.

    Attributes:
        segment_id: The ID of the segment that failed synthesis.
        message: Human-readable error description.
    """

    def __init__(self, message: str, segment_id: str = ""):
        self.segment_id = segment_id
        self.message = message
        super().__init__(message)


class ElevenLabsSynthesizer(VoiceSynthesizer):
    """ElevenLabs TTS provider implementing VoiceSynthesizer interface.

    Calls the ElevenLabs Text-to-Speech API to synthesize Brazilian Portuguese
    speech from translated text. Supports bounded concurrency for parallel
    segment synthesis and per-segment timeout of 30 seconds.

    Attributes:
        config: Synthesis provider configuration.
        cost_rates: Cost rate configuration for billing estimation.
        retry_policy: Retry policy for transient HTTP errors.
        max_concurrency: Maximum parallel API calls (default: 5).
    """

    BASE_URL = "https://api.elevenlabs.io/v1/text-to-speech"

    def __init__(
        self,
        config: SynthesisConfig,
        cost_rates: CostRates,
        retry_policy: RetryPolicy | None = None,
        max_concurrency: int = 5,
    ):
        self.config = config
        self.cost_rates = cost_rates
        self.retry_policy = retry_policy or RetryPolicy()
        self.max_concurrency = max_concurrency
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def synthesize(
        self, segment: Segment, voice: str, output_path: Path
    ) -> Path:
        """Synthesize speech for a translated segment via ElevenLabs API.

        Args:
            segment: Translated segment with text to speak.
            voice: Voice key (e.g. "masculina" or "feminina") mapped to voice ID via config.
            output_path: Path to write output audio file.

        Returns:
            Path to generated audio file.

        Raises:
            SynthesisError: On API failure after retries or timeout.
        """
        voice_id = self.config.voices.get(voice)
        if not voice_id:
            raise SynthesisError(
                f"Voice '{voice}' not found in configuration. "
                f"Available voices: {list(self.config.voices.keys())}",
                segment_id=segment.id,
            )

        url = f"{self.BASE_URL}/{voice_id}"

        headers = {
            "xi-api-key": self.config.api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }

        payload = {
            "text": segment.text,
            "model_id": self.config.model,
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
                "style": 0.0,
                "use_speaker_boost": True,
            },
        }

        async with self._semaphore:
            try:
                audio_content = await self.retry_policy.execute(
                    self._make_request, url, headers, payload
                )
            except httpx.HTTPStatusError as e:
                logger.warning(
                    "Synthesis failed for segment %s: HTTP %d",
                    segment.id,
                    e.response.status_code,
                )
                raise SynthesisError(
                    f"ElevenLabs API returned HTTP {e.response.status_code} "
                    f"for segment '{segment.id}': {e.response.text[:200]}",
                    segment_id=segment.id,
                ) from e
            except httpx.TimeoutException as e:
                logger.warning(
                    "Synthesis timed out for segment %s after 30s",
                    segment.id,
                )
                raise SynthesisError(
                    f"ElevenLabs API timed out (30s) for segment '{segment.id}'",
                    segment_id=segment.id,
                ) from e
            except Exception as e:
                logger.warning(
                    "Unexpected error during synthesis for segment %s: %s",
                    segment.id,
                    str(e),
                )
                raise SynthesisError(
                    f"Unexpected error for segment '{segment.id}': {str(e)}",
                    segment_id=segment.id,
                ) from e

        # Write audio binary to output path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(audio_content)

        logger.info(
            "Synthesized segment %s: %d bytes written to %s",
            segment.id,
            len(audio_content),
            output_path,
        )

        return output_path

    async def _make_request(
        self, url: str, headers: dict, payload: dict
    ) -> bytes:
        """Make the actual HTTP request to ElevenLabs API.

        Args:
            url: The API endpoint URL.
            headers: HTTP headers including API key.
            payload: JSON request body.

        Returns:
            Audio binary content from the response.

        Raises:
            httpx.HTTPStatusError: On non-2xx response.
            httpx.TimeoutException: On request timeout.
        """
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return response.content

    def estimate_cost(self, char_count: int) -> float:
        """Estimate cost in BRL for synthesizing given character count.

        Formula: (char_count / 1000) * elevenlabs_per_1k_chars

        Args:
            char_count: Number of characters to synthesize.

        Returns:
            Estimated cost in Brazilian Reais (BRL).
        """
        if char_count <= 0:
            return 0.0
        return (char_count / 1000) * self.cost_rates.elevenlabs_per_1k_chars

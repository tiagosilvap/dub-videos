"""Unit tests for ElevenLabs voice synthesis provider."""

import asyncio
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import respx

from dubbing.config import CostRates, SynthesisConfig
from dubbing.models.segment import Segment
from dubbing.providers.elevenlabs import ElevenLabsSynthesizer, SynthesisError
from dubbing.utils.retry import RetryPolicy


@pytest.fixture
def synthesis_config():
    """Default synthesis configuration for tests."""
    return SynthesisConfig(
        name="elevenlabs",
        api_key="test-api-key-123",
        voices={
            "masculina": "voice-id-male-123",
            "feminina": "voice-id-female-456",
        },
        model="eleven_multilingual_v2",
        output_format="mp3_44100_128",
    )


@pytest.fixture
def cost_rates():
    """Default cost rates for tests."""
    return CostRates(elevenlabs_per_1k_chars=0.30)


@pytest.fixture
def retry_policy():
    """Retry policy with minimal delays for tests."""
    return RetryPolicy(max_attempts=3, base_delay=0.01)


@pytest.fixture
def synthesizer(synthesis_config, cost_rates, retry_policy):
    """ElevenLabs synthesizer instance for tests."""
    return ElevenLabsSynthesizer(
        config=synthesis_config,
        cost_rates=cost_rates,
        retry_policy=retry_policy,
        max_concurrency=5,
    )


@pytest.fixture
def sample_segment():
    """A sample segment for testing."""
    return Segment(
        id="seg_001",
        start_ms=0,
        end_ms=5000,
        text="Olá, este é um teste de síntese de voz.",
        speaker="narrator",
    )


@pytest.fixture
def fake_audio_bytes():
    """Fake audio binary content to simulate API response."""
    # A minimal fake MP3 header + content (not valid but sufficient for testing)
    return b"\xff\xfb\x90\x00" + b"\x00" * 1024


class TestElevenLabsSynthesizer:
    """Test suite for ElevenLabsSynthesizer."""

    @respx.mock
    @pytest.mark.asyncio
    async def test_synthesize_success_male_voice(
        self, synthesizer, sample_segment, fake_audio_bytes, tmp_path
    ):
        """Successful synthesis with male voice writes audio to output path."""
        output_path = tmp_path / "output" / "seg_001.mp3"

        respx.post(
            "https://api.elevenlabs.io/v1/text-to-speech/voice-id-male-123"
        ).mock(return_value=httpx.Response(200, content=fake_audio_bytes))

        result = await synthesizer.synthesize(
            sample_segment, "masculina", output_path
        )

        assert result == output_path
        assert output_path.exists()
        assert output_path.read_bytes() == fake_audio_bytes

    @respx.mock
    @pytest.mark.asyncio
    async def test_synthesize_success_female_voice(
        self, synthesizer, sample_segment, fake_audio_bytes, tmp_path
    ):
        """Successful synthesis with female voice uses correct voice ID."""
        output_path = tmp_path / "seg_001.mp3"

        route = respx.post(
            "https://api.elevenlabs.io/v1/text-to-speech/voice-id-female-456"
        ).mock(return_value=httpx.Response(200, content=fake_audio_bytes))

        result = await synthesizer.synthesize(
            sample_segment, "feminina", output_path
        )

        assert result == output_path
        assert route.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_synthesize_sends_correct_payload(
        self, synthesizer, sample_segment, fake_audio_bytes, tmp_path
    ):
        """Request payload contains correct text, model, and voice settings."""
        output_path = tmp_path / "seg_001.mp3"

        route = respx.post(
            "https://api.elevenlabs.io/v1/text-to-speech/voice-id-male-123"
        ).mock(return_value=httpx.Response(200, content=fake_audio_bytes))

        await synthesizer.synthesize(sample_segment, "masculina", output_path)

        assert route.called
        request = route.calls[0].request
        import json

        body = json.loads(request.content)
        assert body["text"] == sample_segment.text
        assert body["model_id"] == "eleven_multilingual_v2"
        assert "voice_settings" in body
        assert body["voice_settings"]["stability"] == 0.5
        assert body["voice_settings"]["similarity_boost"] == 0.75

    @respx.mock
    @pytest.mark.asyncio
    async def test_synthesize_sends_correct_headers(
        self, synthesizer, sample_segment, fake_audio_bytes, tmp_path
    ):
        """Request includes API key and correct content/accept headers."""
        output_path = tmp_path / "seg_001.mp3"

        route = respx.post(
            "https://api.elevenlabs.io/v1/text-to-speech/voice-id-male-123"
        ).mock(return_value=httpx.Response(200, content=fake_audio_bytes))

        await synthesizer.synthesize(sample_segment, "masculina", output_path)

        request = route.calls[0].request
        assert request.headers["xi-api-key"] == "test-api-key-123"
        assert request.headers["accept"] == "audio/mpeg"

    @pytest.mark.asyncio
    async def test_synthesize_invalid_voice_raises_error(
        self, synthesizer, sample_segment, tmp_path
    ):
        """Unknown voice key raises SynthesisError with segment ID."""
        output_path = tmp_path / "seg_001.mp3"

        with pytest.raises(SynthesisError) as exc_info:
            await synthesizer.synthesize(
                sample_segment, "unknown_voice", output_path
            )

        assert exc_info.value.segment_id == "seg_001"
        assert "unknown_voice" in str(exc_info.value)

    @respx.mock
    @pytest.mark.asyncio
    async def test_synthesize_http_error_raises_synthesis_error(
        self, synthesizer, sample_segment, tmp_path
    ):
        """Non-transient HTTP error raises SynthesisError after retries."""
        output_path = tmp_path / "seg_001.mp3"

        respx.post(
            "https://api.elevenlabs.io/v1/text-to-speech/voice-id-male-123"
        ).mock(return_value=httpx.Response(401, text="Unauthorized"))

        with pytest.raises(SynthesisError) as exc_info:
            await synthesizer.synthesize(
                sample_segment, "masculina", output_path
            )

        assert exc_info.value.segment_id == "seg_001"
        assert "401" in str(exc_info.value)

    @respx.mock
    @pytest.mark.asyncio
    async def test_synthesize_transient_error_retries(
        self, synthesizer, sample_segment, fake_audio_bytes, tmp_path
    ):
        """Transient errors trigger retries; succeeds on last attempt."""
        output_path = tmp_path / "seg_001.mp3"

        route = respx.post(
            "https://api.elevenlabs.io/v1/text-to-speech/voice-id-male-123"
        ).mock(
            side_effect=[
                httpx.Response(500, text="Internal Server Error"),
                httpx.Response(502, text="Bad Gateway"),
                httpx.Response(200, content=fake_audio_bytes),
            ]
        )

        result = await synthesizer.synthesize(
            sample_segment, "masculina", output_path
        )

        assert result == output_path
        assert output_path.exists()
        assert route.call_count == 3

    @respx.mock
    @pytest.mark.asyncio
    async def test_synthesize_all_retries_exhausted(
        self, synthesizer, sample_segment, tmp_path
    ):
        """All transient retries exhausted raises SynthesisError."""
        output_path = tmp_path / "seg_001.mp3"

        respx.post(
            "https://api.elevenlabs.io/v1/text-to-speech/voice-id-male-123"
        ).mock(return_value=httpx.Response(500, text="Server Error"))

        with pytest.raises(SynthesisError) as exc_info:
            await synthesizer.synthesize(
                sample_segment, "masculina", output_path
            )

        assert exc_info.value.segment_id == "seg_001"
        assert "500" in str(exc_info.value)

    @respx.mock
    @pytest.mark.asyncio
    async def test_synthesize_timeout_raises_synthesis_error(
        self, synthesizer, sample_segment, tmp_path
    ):
        """Timeout raises SynthesisError with segment ID."""
        output_path = tmp_path / "seg_001.mp3"

        respx.post(
            "https://api.elevenlabs.io/v1/text-to-speech/voice-id-male-123"
        ).mock(side_effect=httpx.ReadTimeout("Connection timed out"))

        with pytest.raises(SynthesisError) as exc_info:
            await synthesizer.synthesize(
                sample_segment, "masculina", output_path
            )

        assert exc_info.value.segment_id == "seg_001"
        assert "timed out" in str(exc_info.value).lower()

    @respx.mock
    @pytest.mark.asyncio
    async def test_synthesize_creates_parent_directories(
        self, synthesizer, sample_segment, fake_audio_bytes, tmp_path
    ):
        """Output path parent directories are created automatically."""
        output_path = tmp_path / "deep" / "nested" / "dir" / "seg_001.mp3"

        respx.post(
            "https://api.elevenlabs.io/v1/text-to-speech/voice-id-male-123"
        ).mock(return_value=httpx.Response(200, content=fake_audio_bytes))

        result = await synthesizer.synthesize(
            sample_segment, "masculina", output_path
        )

        assert result == output_path
        assert output_path.exists()

    @respx.mock
    @pytest.mark.asyncio
    async def test_synthesize_concurrency_bounded(
        self, synthesis_config, cost_rates, fake_audio_bytes, tmp_path
    ):
        """Concurrent synthesis requests are bounded by semaphore."""
        max_concurrent = 2
        synthesizer = ElevenLabsSynthesizer(
            config=synthesis_config,
            cost_rates=cost_rates,
            retry_policy=RetryPolicy(max_attempts=1, base_delay=0.01),
            max_concurrency=max_concurrent,
        )

        # Track concurrent calls
        concurrent_count = 0
        max_observed_concurrent = 0

        async def delayed_response(request):
            nonlocal concurrent_count, max_observed_concurrent
            concurrent_count += 1
            max_observed_concurrent = max(
                max_observed_concurrent, concurrent_count
            )
            await asyncio.sleep(0.05)
            concurrent_count -= 1
            return httpx.Response(200, content=fake_audio_bytes)

        respx.post(
            url__startswith="https://api.elevenlabs.io/v1/text-to-speech/"
        ).mock(side_effect=delayed_response)

        segments = [
            Segment(
                id=f"seg_{i:03d}",
                start_ms=i * 1000,
                end_ms=(i + 1) * 1000,
                text=f"Segmento número {i}.",
            )
            for i in range(5)
        ]

        tasks = [
            synthesizer.synthesize(
                seg, "masculina", tmp_path / f"{seg.id}.mp3"
            )
            for seg in segments
        ]
        await asyncio.gather(*tasks)

        assert max_observed_concurrent <= max_concurrent


class TestEstimateCost:
    """Test suite for cost estimation."""

    def test_estimate_cost_basic(self, synthesizer):
        """1000 chars costs exactly the rate per 1k chars."""
        cost = synthesizer.estimate_cost(1000)
        assert cost == pytest.approx(0.30)

    def test_estimate_cost_zero_chars(self, synthesizer):
        """Zero characters returns zero cost."""
        cost = synthesizer.estimate_cost(0)
        assert cost == 0.0

    def test_estimate_cost_negative_chars(self, synthesizer):
        """Negative character count returns zero cost."""
        cost = synthesizer.estimate_cost(-100)
        assert cost == 0.0

    def test_estimate_cost_500_chars(self, synthesizer):
        """500 chars costs half the rate per 1k chars."""
        cost = synthesizer.estimate_cost(500)
        assert cost == pytest.approx(0.15)

    def test_estimate_cost_2500_chars(self, synthesizer):
        """2500 chars costs 2.5x the rate per 1k chars."""
        cost = synthesizer.estimate_cost(2500)
        assert cost == pytest.approx(0.75)

    def test_estimate_cost_with_custom_rate(self):
        """Cost calculation uses the configured rate."""
        config = SynthesisConfig(
            name="elevenlabs",
            api_key="key",
            voices={"masculina": "id"},
            model="eleven_multilingual_v2",
            output_format="mp3_44100_128",
        )
        rates = CostRates(elevenlabs_per_1k_chars=0.50)
        synthesizer = ElevenLabsSynthesizer(config=config, cost_rates=rates)

        cost = synthesizer.estimate_cost(2000)
        assert cost == pytest.approx(1.00)

"""Unit tests for the provider factory module.

Tests provider loading from configuration, unknown provider handling,
initialization failure handling, and timeout enforcement.
"""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from dubbing.config import (
    CostRates,
    FullPipelineConfig,
    ProvidersConfig,
    RetryConfig,
    SeparatorConfig,
    SynthesisConfig,
    TranscriptionConfig,
    TranslationConfig,
)
from dubbing.provider_factory import (
    INIT_TIMEOUT_SECONDS,
    ProviderError,
    _resolve_provider_class,
    create_providers,
)


@pytest.fixture
def valid_config() -> FullPipelineConfig:
    """Create a valid FullPipelineConfig for testing."""
    return FullPipelineConfig(
        providers=ProvidersConfig(
            transcription=TranscriptionConfig(
                name="whisper",
                api_key="test-key-openai",
                model="whisper-1",
                language="en",
            ),
            translation=TranslationConfig(
                name="gpt4o",
                api_key="test-key-openai",
                model="gpt-4o",
            ),
            synthesis=SynthesisConfig(
                name="elevenlabs",
                api_key="test-key-elevenlabs",
                voices={"masculina": "voice-id-male", "feminina": "voice-id-female"},
            ),
            separator=SeparatorConfig(
                name="demucs",
                model="htdemucs",
                device="cpu",
            ),
        ),
        costs=CostRates(),
        retry=RetryConfig(),
    )


class TestResolveProviderClass:
    """Tests for _resolve_provider_class."""

    def test_resolves_whisper_provider(self):
        """Should resolve 'whisper' to WhisperTranscriptionEngine class."""
        cls = _resolve_provider_class("transcription", "whisper")
        from dubbing.providers.whisper import WhisperTranscriptionEngine

        assert cls is WhisperTranscriptionEngine

    def test_resolves_gpt4o_provider(self):
        """Should resolve 'gpt4o' to GPT4oTranslationProvider class."""
        cls = _resolve_provider_class("translation", "gpt4o")
        from dubbing.providers.gpt4o import GPT4oTranslationProvider

        assert cls is GPT4oTranslationProvider

    def test_resolves_elevenlabs_provider(self):
        """Should resolve 'elevenlabs' to ElevenLabsSynthesizer class."""
        cls = _resolve_provider_class("synthesis", "elevenlabs")
        from dubbing.providers.elevenlabs import ElevenLabsSynthesizer

        assert cls is ElevenLabsSynthesizer

    def test_resolves_demucs_provider(self):
        """Should resolve 'demucs' to DemucsAudioSeparator class."""
        cls = _resolve_provider_class("separation", "demucs")
        from dubbing.providers.demucs import DemucsAudioSeparator

        assert cls is DemucsAudioSeparator

    def test_unknown_provider_raises_error(self):
        """Should raise ProviderError with available providers listed."""
        with pytest.raises(ProviderError) as exc_info:
            _resolve_provider_class("transcription", "unknown_engine")

        error = exc_info.value
        assert error.module == "transcription"
        assert error.provider_name == "unknown_engine"
        assert "unknown_engine" in str(error)
        assert "whisper" in str(error)

    def test_unknown_module_raises_error(self):
        """Should raise ProviderError for unknown module."""
        with pytest.raises(ProviderError) as exc_info:
            _resolve_provider_class("nonexistent_module", "whisper")

        error = exc_info.value
        assert error.module == "nonexistent_module"
        assert error.provider_name == "whisper"

    def test_error_message_lists_available_providers(self):
        """Error message should list available provider names for the module."""
        with pytest.raises(ProviderError, match="Available: whisper"):
            _resolve_provider_class("transcription", "azure_speech")


class TestCreateProviders:
    """Tests for create_providers."""

    def test_creates_all_providers_with_valid_config(self, valid_config):
        """Should create all four providers when config is valid."""
        from dubbing.interfaces import (
            AudioSeparator,
            TranscriptionEngine,
            TranslationEngine,
            VoiceSynthesizer,
        )

        transcriber, translator, synthesizer, separator = create_providers(valid_config)

        assert isinstance(transcriber, TranscriptionEngine)
        assert isinstance(translator, TranslationEngine)
        assert isinstance(synthesizer, VoiceSynthesizer)
        assert isinstance(separator, AudioSeparator)

    def test_unknown_transcription_provider_raises_error(self, valid_config):
        """Should raise ProviderError if transcription provider name is unknown."""
        valid_config.providers.transcription.name = "azure_speech"

        with pytest.raises(ProviderError) as exc_info:
            create_providers(valid_config)

        error = exc_info.value
        assert error.module == "transcription"
        assert error.provider_name == "azure_speech"
        assert "Available: whisper" in str(error)

    def test_unknown_translation_provider_raises_error(self, valid_config):
        """Should raise ProviderError if translation provider name is unknown."""
        valid_config.providers.translation.name = "deepl"

        with pytest.raises(ProviderError) as exc_info:
            create_providers(valid_config)

        error = exc_info.value
        assert error.module == "translation"
        assert error.provider_name == "deepl"
        assert "Available: gpt4o" in str(error)

    def test_unknown_synthesis_provider_raises_error(self, valid_config):
        """Should raise ProviderError if synthesis provider name is unknown."""
        valid_config.providers.synthesis.name = "google_tts"

        with pytest.raises(ProviderError) as exc_info:
            create_providers(valid_config)

        error = exc_info.value
        assert error.module == "synthesis"
        assert error.provider_name == "google_tts"
        assert "Available: elevenlabs" in str(error)

    def test_unknown_separation_provider_raises_error(self, valid_config):
        """Should raise ProviderError if separation provider name is unknown."""
        valid_config.providers.separator.name = "spleeter"

        with pytest.raises(ProviderError) as exc_info:
            create_providers(valid_config)

        error = exc_info.value
        assert error.module == "separation"
        assert error.provider_name == "spleeter"
        assert "Available: demucs" in str(error)

    def test_retry_policy_from_config(self, valid_config):
        """Should build RetryPolicy from config.retry settings."""
        valid_config.retry.max_attempts = 5
        valid_config.retry.base_delay_seconds = 3

        transcriber, _, _, _ = create_providers(valid_config)
        # Verify the retry policy was applied
        assert transcriber._retry_policy.max_attempts == 5
        assert transcriber._retry_policy.base_delay == 3.0

    def test_cost_rates_passed_to_providers(self, valid_config):
        """Should pass cost_rates from config to providers that accept it."""
        valid_config.costs.whisper_per_minute = 0.50

        transcriber, translator, synthesizer, _ = create_providers(valid_config)
        assert transcriber._cost_rates.whisper_per_minute == 0.50
        assert translator.cost_rates is valid_config.costs
        assert synthesizer.cost_rates is valid_config.costs


class TestProviderInitTimeout:
    """Tests for timeout enforcement during provider initialization."""

    def test_timeout_raises_provider_error(self, valid_config):
        """Should raise ProviderError if initialization takes > 30s."""
        # Mock the transcription class to block forever
        class SlowProvider:
            def __init__(self, **kwargs):
                time.sleep(60)  # Block longer than timeout

        with patch(
            "dubbing.provider_factory._resolve_provider_class"
        ) as mock_resolve:
            # Only mock transcription to be slow, others resolve normally
            original_resolve = _resolve_provider_class

            def side_effect(module, name):
                if module == "transcription":
                    return SlowProvider
                return original_resolve(module, name)

            mock_resolve.side_effect = side_effect

            # Use a short timeout for testing
            with patch("dubbing.provider_factory.INIT_TIMEOUT_SECONDS", 0.5):
                with pytest.raises(ProviderError) as exc_info:
                    create_providers(valid_config)

                error = exc_info.value
                assert "failed to initialize within" in str(error)
                assert error.module == "transcription"
                assert error.provider_name == "whisper"

    def test_init_exception_raises_provider_error(self, valid_config):
        """Should raise ProviderError with error details when init raises."""

        class FailingProvider:
            def __init__(self, **kwargs):
                raise RuntimeError("Cannot connect to API")

        with patch(
            "dubbing.provider_factory._resolve_provider_class"
        ) as mock_resolve:
            original_resolve = _resolve_provider_class

            def side_effect(module, name):
                if module == "transcription":
                    return FailingProvider
                return original_resolve(module, name)

            mock_resolve.side_effect = side_effect

            with pytest.raises(ProviderError) as exc_info:
                create_providers(valid_config)

            error = exc_info.value
            assert "Cannot connect to API" in str(error)
            assert error.module == "transcription"
            assert error.provider_name == "whisper"


class TestProviderError:
    """Tests for the ProviderError exception."""

    def test_error_has_module_and_provider_name(self):
        """ProviderError should store module and provider_name attributes."""
        error = ProviderError(
            "Provider 'x' not found for module 'y'. Available: a, b",
            module="y",
            provider_name="x",
        )
        assert error.module == "y"
        assert error.provider_name == "x"
        assert "Provider 'x' not found" in str(error)

    def test_error_with_empty_attributes(self):
        """ProviderError should work with empty module/provider_name."""
        error = ProviderError("Generic failure")
        assert error.module == ""
        assert error.provider_name == ""

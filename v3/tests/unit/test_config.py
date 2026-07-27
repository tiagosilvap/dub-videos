"""Unit tests for the configuration module."""

import os
from pathlib import Path
from textwrap import dedent

import pytest

from dubbing.config import (
    AssemblyConfig,
    ConfigurationError,
    CostRates,
    FullPipelineConfig,
    LoggingConfig,
    PipelineConfig,
    RetryConfig,
    SeparatorConfig,
    SyncConfig,
    SynthesisConfig,
    TranscriptionConfig,
    TranslationConfig,
    load_config,
)


# --- Helper fixtures ---


@pytest.fixture
def valid_yaml_content() -> str:
    """A valid YAML config string with literal API keys (no env var interpolation)."""
    return dedent("""\
        pipeline:
          max_segment_words: 80
          min_pause_ms: 300
          max_file_size_gb: 10
          parallel_synthesis_workers: 5

        providers:
          transcription:
            name: whisper
            api_key: sk-test-key-123
            model: whisper-1
            language: en

          translation:
            name: gpt4o
            api_key: sk-test-key-123
            model: gpt-4o
            temperature: 0.3
            max_context_segments: 3

          synthesis:
            name: elevenlabs
            api_key: el-test-key-456
            voices:
              masculina: "pNInz6obpgDQGcFmaJgB"
              feminina: "EXAVITQu4vr4xnSDxMaL"
            model: eleven_multilingual_v2
            output_format: mp3_44100_128

          separator:
            name: demucs
            model: htdemucs
            device: cpu

        sync:
          max_speed_factor: 1.25
          max_start_offset_ms: 500
          max_delay_ms: 2000
          overflow_threshold: 0.15
          min_pause_ms: 200
          pause_preservation_ratio: 0.70
          pause_borrow_ratio: 0.50

        assembly:
          output_format: mp4
          audio_codec: aac
          audio_bitrate: 128k
          audio_sample_rate: 48000
          audio_channels: 2
          background_attenuation_db: -6
          embed_subtitles: true

        costs:
          whisper_per_minute: 0.20
          gpt4o_per_1k_input_tokens: 0.0175
          gpt4o_per_1k_output_tokens: 0.07
          elevenlabs_per_1k_chars: 0.30
          usd_to_brl: 5.50

        retry:
          max_attempts: 3
          base_delay_seconds: 2
          transient_status_codes: [429, 500, 502, 503]

        logging:
          level: INFO
          format: structured
    """)


@pytest.fixture
def config_file(tmp_path: Path, valid_yaml_content: str) -> Path:
    """Write a valid config YAML to a temp file and return its path."""
    p = tmp_path / "config.yaml"
    p.write_text(valid_yaml_content, encoding="utf-8")
    return p


# --- Tests for load_config with valid YAML ---


class TestLoadConfigValid:
    def test_loads_full_config_successfully(self, config_file: Path):
        config = load_config(config_file)
        assert isinstance(config, FullPipelineConfig)

    def test_pipeline_section_values(self, config_file: Path):
        config = load_config(config_file)
        assert config.pipeline.max_segment_words == 80
        assert config.pipeline.min_pause_ms == 300
        assert config.pipeline.max_file_size_gb == 10
        assert config.pipeline.parallel_synthesis_workers == 5

    def test_transcription_provider_values(self, config_file: Path):
        config = load_config(config_file)
        assert config.providers.transcription.name == "whisper"
        assert config.providers.transcription.api_key == "sk-test-key-123"
        assert config.providers.transcription.model == "whisper-1"
        assert config.providers.transcription.language == "en"

    def test_translation_provider_values(self, config_file: Path):
        config = load_config(config_file)
        assert config.providers.translation.name == "gpt4o"
        assert config.providers.translation.temperature == 0.3
        assert config.providers.translation.max_context_segments == 3

    def test_synthesis_provider_values(self, config_file: Path):
        config = load_config(config_file)
        assert config.providers.synthesis.name == "elevenlabs"
        assert config.providers.synthesis.voices["masculina"] == "pNInz6obpgDQGcFmaJgB"
        assert config.providers.synthesis.voices["feminina"] == "EXAVITQu4vr4xnSDxMaL"

    def test_separator_provider_values(self, config_file: Path):
        config = load_config(config_file)
        assert config.providers.separator.name == "demucs"
        assert config.providers.separator.model == "htdemucs"
        assert config.providers.separator.device == "cpu"
        # Separator doesn't require api_key
        assert config.providers.separator.api_key == ""

    def test_sync_section_values(self, config_file: Path):
        config = load_config(config_file)
        assert config.sync.max_speed_factor == 1.25
        assert config.sync.max_start_offset_ms == 500
        assert config.sync.max_delay_ms == 2000
        assert config.sync.overflow_threshold == 0.15
        assert config.sync.min_pause_ms == 200
        assert config.sync.pause_preservation_ratio == 0.70
        assert config.sync.pause_borrow_ratio == 0.50

    def test_assembly_section_values(self, config_file: Path):
        config = load_config(config_file)
        assert config.assembly.output_format == "mp4"
        assert config.assembly.audio_codec == "aac"
        assert config.assembly.audio_bitrate == "128k"
        assert config.assembly.audio_sample_rate == 48000
        assert config.assembly.audio_channels == 2
        assert config.assembly.background_attenuation_db == -6
        assert config.assembly.embed_subtitles is True

    def test_costs_section_values(self, config_file: Path):
        config = load_config(config_file)
        assert config.costs.whisper_per_minute == 0.20
        assert config.costs.gpt4o_per_1k_input_tokens == 0.0175
        assert config.costs.gpt4o_per_1k_output_tokens == 0.07
        assert config.costs.elevenlabs_per_1k_chars == 0.30
        assert config.costs.usd_to_brl == 5.50

    def test_retry_section_values(self, config_file: Path):
        config = load_config(config_file)
        assert config.retry.max_attempts == 3
        assert config.retry.base_delay_seconds == 2
        assert config.retry.transient_status_codes == [429, 500, 502, 503]

    def test_logging_section_values(self, config_file: Path):
        config = load_config(config_file)
        assert config.logging.level == "INFO"
        assert config.logging.format == "structured"


# --- Tests for environment variable interpolation ---


class TestEnvVarInterpolation:
    def test_interpolates_env_vars_in_api_keys(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-real-openai-key")
        monkeypatch.setenv("ELEVENLABS_API_KEY", "el-real-elevenlabs-key")

        yaml_content = dedent("""\
            providers:
              transcription:
                name: whisper
                api_key: ${OPENAI_API_KEY}
                model: whisper-1
                language: en
              translation:
                name: gpt4o
                api_key: ${OPENAI_API_KEY}
                model: gpt-4o
              synthesis:
                name: elevenlabs
                api_key: ${ELEVENLABS_API_KEY}
                voices:
                  masculina: "voice1"
              separator:
                name: demucs
                model: htdemucs
                device: cpu
        """)

        p = tmp_path / "config.yaml"
        p.write_text(yaml_content, encoding="utf-8")

        config = load_config(p)
        assert config.providers.transcription.api_key == "sk-real-openai-key"
        assert config.providers.translation.api_key == "sk-real-openai-key"
        assert config.providers.synthesis.api_key == "el-real-elevenlabs-key"

    def test_missing_env_var_raises_configuration_error(self, tmp_path: Path, monkeypatch):
        # Ensure the env var is NOT set
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("ELEVENLABS_API_KEY", "el-key")

        yaml_content = dedent("""\
            providers:
              transcription:
                name: whisper
                api_key: ${OPENAI_API_KEY}
              translation:
                name: gpt4o
                api_key: ${OPENAI_API_KEY}
              synthesis:
                name: elevenlabs
                api_key: ${ELEVENLABS_API_KEY}
                voices:
                  masculina: "v1"
              separator:
                name: demucs
        """)

        p = tmp_path / "config.yaml"
        p.write_text(yaml_content, encoding="utf-8")

        with pytest.raises(ConfigurationError) as exc_info:
            load_config(p)

        assert "api_key" in exc_info.value.message
        assert exc_info.value.key == "api_key"
        assert exc_info.value.module == "transcription"


# --- Tests for missing/invalid files ---


class TestLoadConfigErrors:
    def test_file_not_found_raises_error(self, tmp_path: Path):
        non_existent = tmp_path / "does_not_exist.yaml"
        with pytest.raises(ConfigurationError) as exc_info:
            load_config(non_existent)
        assert "not found" in exc_info.value.message

    def test_invalid_yaml_raises_error(self, tmp_path: Path):
        p = tmp_path / "bad.yaml"
        p.write_text("{{invalid yaml: [", encoding="utf-8")
        with pytest.raises(ConfigurationError) as exc_info:
            load_config(p)
        assert "Invalid YAML" in exc_info.value.message

    def test_non_dict_yaml_raises_error(self, tmp_path: Path):
        p = tmp_path / "list.yaml"
        p.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ConfigurationError) as exc_info:
            load_config(p)
        assert "mapping" in exc_info.value.message

    def test_missing_providers_section_raises_error(self, tmp_path: Path):
        p = tmp_path / "no_providers.yaml"
        p.write_text("pipeline:\n  max_segment_words: 80\n", encoding="utf-8")
        with pytest.raises(ConfigurationError) as exc_info:
            load_config(p)
        # When providers section is missing, we get a missing api_key error
        assert exc_info.value.key == "api_key"
        assert exc_info.value.module == "transcription"


# --- Tests for individual model validation ---


class TestModelValidation:
    def test_transcription_config_empty_api_key_fails(self):
        with pytest.raises(ValueError, match="api_key must not be empty"):
            TranscriptionConfig(name="whisper", api_key="   ")

    def test_translation_config_temperature_bounds(self):
        # Valid at boundary
        config = TranslationConfig(name="gpt4o", api_key="key", temperature=0.0)
        assert config.temperature == 0.0

        config = TranslationConfig(name="gpt4o", api_key="key", temperature=2.0)
        assert config.temperature == 2.0

        # Invalid
        with pytest.raises(ValueError):
            TranslationConfig(name="gpt4o", api_key="key", temperature=2.1)

        with pytest.raises(ValueError):
            TranslationConfig(name="gpt4o", api_key="key", temperature=-0.1)

    def test_translation_config_max_context_segments_bounds(self):
        with pytest.raises(ValueError):
            TranslationConfig(name="gpt4o", api_key="key", max_context_segments=0)
        with pytest.raises(ValueError):
            TranslationConfig(name="gpt4o", api_key="key", max_context_segments=11)

    def test_synthesis_config_empty_api_key_fails(self):
        with pytest.raises(ValueError, match="api_key must not be empty"):
            SynthesisConfig(name="el", api_key="", voices={"m": "v1"})

    def test_separator_config_allows_empty_api_key(self):
        config = SeparatorConfig(name="demucs")
        assert config.api_key == ""

    def test_separator_config_device_literal(self):
        config = SeparatorConfig(name="demucs", device="cuda")
        assert config.device == "cuda"

        with pytest.raises(ValueError):
            SeparatorConfig(name="demucs", device="tpu")

    def test_sync_config_max_speed_factor_bounds(self):
        # Must be > 1.0
        with pytest.raises(ValueError):
            SyncConfig(max_speed_factor=1.0)
        with pytest.raises(ValueError):
            SyncConfig(max_speed_factor=0.5)
        # Must be <= 2.0
        with pytest.raises(ValueError):
            SyncConfig(max_speed_factor=2.1)

    def test_sync_config_ratio_bounds(self):
        with pytest.raises(ValueError):
            SyncConfig(pause_preservation_ratio=1.1)
        with pytest.raises(ValueError):
            SyncConfig(pause_borrow_ratio=-0.1)

    def test_assembly_config_attenuation_bounds(self):
        with pytest.raises(ValueError):
            AssemblyConfig(background_attenuation_db=-21)
        with pytest.raises(ValueError):
            AssemblyConfig(background_attenuation_db=1)

    def test_retry_config_max_attempts_bounds(self):
        with pytest.raises(ValueError):
            RetryConfig(max_attempts=0)
        with pytest.raises(ValueError):
            RetryConfig(max_attempts=11)

    def test_logging_config_valid_levels(self):
        for level in ["DEBUG", "INFO", "WARN", "WARNING", "ERROR"]:
            config = LoggingConfig(level=level)
            assert config.level == level

        with pytest.raises(ValueError):
            LoggingConfig(level="TRACE")

    def test_logging_config_valid_formats(self):
        config = LoggingConfig(format="plain")
        assert config.format == "plain"

        with pytest.raises(ValueError):
            LoggingConfig(format="json")

    def test_pipeline_config_defaults(self):
        config = PipelineConfig()
        assert config.max_segment_words == 80
        assert config.min_pause_ms == 300
        assert config.max_file_size_gb == 10
        assert config.parallel_synthesis_workers == 5

    def test_cost_rates_defaults(self):
        config = CostRates()
        assert config.whisper_per_minute == 0.20
        assert config.usd_to_brl == 5.50


# --- Tests for ConfigurationError attributes ---


class TestConfigurationError:
    def test_error_has_key_and_module(self):
        err = ConfigurationError("test message", key="api_key", module="transcription")
        assert err.key == "api_key"
        assert err.module == "transcription"
        assert str(err) == "test message"

    def test_error_default_empty_key_module(self):
        err = ConfigurationError("simple error")
        assert err.key == ""
        assert err.module == ""

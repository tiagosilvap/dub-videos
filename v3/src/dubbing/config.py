"""Configuration models with pydantic validation.

Provides pydantic models for all pipeline configuration sections
and a `load_config` function that reads YAML, interpolates environment
variables, validates required keys, and returns a fully validated config.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class ConfigurationError(Exception):
    """Raised when configuration validation fails.

    Attributes:
        message: Human-readable error description.
        key: The configuration key that failed validation.
        module: The module/section the key belongs to.
    """

    def __init__(self, message: str, key: str = "", module: str = ""):
        self.message = message
        self.key = key
        self.module = module
        super().__init__(message)


# --- Environment variable interpolation ---

_ENV_VAR_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _interpolate_env_vars(value: str) -> str:
    """Replace ${VAR_NAME} patterns with the corresponding environment variable value.

    Returns the interpolated string. If the env var is not set, returns an empty string
    for that placeholder.
    """
    if not isinstance(value, str):
        return value

    def _replace(match: re.Match) -> str:
        var_name = match.group(1)
        return os.environ.get(var_name, "")

    return _ENV_VAR_PATTERN.sub(_replace, value)


def _interpolate_recursive(data: object) -> object:
    """Recursively walk a data structure and interpolate env vars in string values."""
    if isinstance(data, str):
        return _interpolate_env_vars(data)
    elif isinstance(data, dict):
        return {k: _interpolate_recursive(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [_interpolate_recursive(item) for item in data]
    return data


# --- Pydantic configuration models ---


class PipelineConfig(BaseModel):
    """Top-level pipeline settings."""

    max_segment_words: int = Field(default=80, ge=1)
    min_pause_ms: int = Field(default=300, ge=0)
    max_file_size_gb: int = Field(default=10, ge=1)
    parallel_synthesis_workers: int = Field(default=5, ge=1, le=20)


class TranscriptionConfig(BaseModel):
    """Transcription provider configuration."""

    name: str
    api_key: str
    model: str = "whisper-1"
    language: str = "en"

    @field_validator("api_key")
    @classmethod
    def api_key_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("api_key must not be empty")
        return v


class TranslationConfig(BaseModel):
    """Translation provider configuration."""

    name: str
    api_key: str
    model: str = "gpt-4o"
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_context_segments: int = Field(default=3, ge=1, le=10)

    @field_validator("api_key")
    @classmethod
    def api_key_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("api_key must not be empty")
        return v


class SynthesisConfig(BaseModel):
    """Voice synthesis provider configuration."""

    name: str
    api_key: str
    voices: dict[str, str]
    model: str = "eleven_multilingual_v2"
    output_format: str = "mp3_44100_128"

    @field_validator("api_key")
    @classmethod
    def api_key_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("api_key must not be empty")
        return v


class SeparatorConfig(BaseModel):
    """Audio separator provider configuration (runs locally, no API key needed)."""

    name: str
    api_key: str = ""
    model: str = "htdemucs"
    device: Literal["cpu", "cuda"] = "cpu"


class SyncConfig(BaseModel):
    """Synchronization engine configuration."""

    max_speed_factor: float = Field(default=1.25, gt=1.0, le=2.0)
    max_start_offset_ms: int = Field(default=500, ge=0)
    max_delay_ms: int = Field(default=2000, ge=0)
    overflow_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    min_pause_ms: int = Field(default=200, ge=0)
    pause_preservation_ratio: float = Field(default=0.70, ge=0.0, le=1.0)
    pause_borrow_ratio: float = Field(default=0.50, ge=0.0, le=1.0)


class AssemblyConfig(BaseModel):
    """Video assembly configuration."""

    output_format: str = "mp4"
    audio_codec: str = "aac"
    audio_bitrate: str = "128k"
    audio_sample_rate: int = Field(default=48000, ge=8000)
    audio_channels: int = Field(default=2, ge=1, le=8)
    background_attenuation_db: int = Field(default=-6, ge=-20, le=0)
    embed_subtitles: bool = True


class CostRates(BaseModel):
    """Cost rate configuration for billing estimation."""

    whisper_per_minute: float = Field(default=0.20, ge=0.0)
    gpt4o_per_1k_input_tokens: float = Field(default=0.0175, ge=0.0)
    gpt4o_per_1k_output_tokens: float = Field(default=0.07, ge=0.0)
    elevenlabs_per_1k_chars: float = Field(default=0.30, ge=0.0)
    usd_to_brl: float = Field(default=5.50, ge=0.0)


class RetryConfig(BaseModel):
    """Retry policy configuration."""

    max_attempts: int = Field(default=3, ge=1, le=10)
    base_delay_seconds: int = Field(default=2, ge=1)
    transient_status_codes: list[int] = Field(
        default_factory=lambda: [429, 500, 502, 503]
    )


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: Literal["DEBUG", "INFO", "WARN", "WARNING", "ERROR"] = "INFO"
    format: Literal["structured", "plain"] = "structured"


class ProvidersConfig(BaseModel):
    """Container for all provider configurations."""

    transcription: TranscriptionConfig
    translation: TranslationConfig
    synthesis: SynthesisConfig
    separator: SeparatorConfig


class FullPipelineConfig(BaseModel):
    """Top-level configuration model that combines all sections."""

    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    providers: ProvidersConfig
    sync: SyncConfig = Field(default_factory=SyncConfig)
    assembly: AssemblyConfig = Field(default_factory=AssemblyConfig)
    costs: CostRates = Field(default_factory=CostRates)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


# --- YAML loading ---


def _validate_required_env_vars(raw_data: dict) -> None:
    """Check for unresolved env vars in required api_key fields before pydantic validation.

    Raises ConfigurationError if a required api_key resolves to empty string after
    environment variable interpolation.
    """
    providers = raw_data.get("providers", {})
    if not isinstance(providers, dict):
        return

    # Modules where api_key is required
    required_api_key_modules = ["transcription", "translation", "synthesis"]

    for module_name in required_api_key_modules:
        module_config = providers.get(module_name, {})
        if not isinstance(module_config, dict):
            continue

        api_key = module_config.get("api_key", "")
        if not api_key or not api_key.strip():
            # Try to find original env var name from the raw YAML
            raise ConfigurationError(
                f"Required configuration key 'api_key' is missing or empty "
                f"for module '{module_name}'. "
                f"Ensure the corresponding environment variable is set.",
                key="api_key",
                module=module_name,
            )


def load_config(path: Path) -> FullPipelineConfig:
    """Load and validate pipeline configuration from a YAML file.

    Steps:
    1. Read the YAML file
    2. Interpolate environment variables (${VAR_NAME} patterns)
    3. Validate required keys are present and non-empty
    4. Parse with pydantic for full validation

    Args:
        path: Path to the YAML configuration file.

    Returns:
        A fully validated FullPipelineConfig instance.

    Raises:
        ConfigurationError: If the file cannot be read, required keys are missing,
            or validation fails.
    """
    if not path.exists():
        raise ConfigurationError(
            f"Configuration file not found: {path}",
            key="config_file",
            module="pipeline",
        )

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigurationError(
            f"Cannot read configuration file: {path} — {e}",
            key="config_file",
            module="pipeline",
        ) from e

    try:
        raw_data = yaml.safe_load(raw_text)
    except yaml.YAMLError as e:
        raise ConfigurationError(
            f"Invalid YAML in configuration file: {path} — {e}",
            key="config_file",
            module="pipeline",
        ) from e

    if not isinstance(raw_data, dict):
        raise ConfigurationError(
            f"Configuration file must contain a YAML mapping, got {type(raw_data).__name__}",
            key="config_file",
            module="pipeline",
        )

    # Interpolate environment variables
    interpolated = _interpolate_recursive(raw_data)

    # Validate required env vars resolved properly
    _validate_required_env_vars(interpolated)

    # Parse with pydantic
    try:
        config = FullPipelineConfig.model_validate(interpolated)
    except Exception as e:
        raise ConfigurationError(
            f"Configuration validation failed: {e}",
            key="",
            module="pipeline",
        ) from e

    return config

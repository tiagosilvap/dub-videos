"""Provider factory that loads implementations based on configuration.

Maps provider names from the config file to their implementation classes
and instantiates them with proper configuration, cost rates, and retry policies.
Supports selection of one provider per module without code changes.

Requirements: 14.2, 14.3, 14.6
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

from dubbing.config import FullPipelineConfig
from dubbing.interfaces import (
    AudioSeparator,
    TranscriptionEngine,
    TranslationEngine,
    VoiceSynthesizer,
)
from dubbing.utils.retry import RetryPolicy

logger = logging.getLogger(__name__)

# Timeout for provider initialization in seconds
INIT_TIMEOUT_SECONDS = 30


class ProviderError(Exception):
    """Raised when a provider cannot be loaded or initialized.

    Attributes:
        module: The pipeline module that failed (e.g., 'transcription').
        provider_name: The provider name from configuration.
        message: Human-readable error description.
    """

    def __init__(self, message: str, module: str = "", provider_name: str = ""):
        self.module = module
        self.provider_name = provider_name
        super().__init__(message)


# Registry mapping provider names to their implementation classes (lazy imports)
_PROVIDER_REGISTRY: dict[str, dict[str, str]] = {
    "transcription": {
        "whisper": "dubbing.providers.whisper.WhisperTranscriptionEngine",
    },
    "translation": {
        "gpt4o": "dubbing.providers.gpt4o.GPT4oTranslationProvider",
    },
    "synthesis": {
        "elevenlabs": "dubbing.providers.elevenlabs.ElevenLabsSynthesizer",
    },
    "separation": {
        "demucs": "dubbing.providers.demucs.DemucsAudioSeparator",
    },
}


def _get_available_providers(module: str) -> list[str]:
    """Get available provider names for a given module."""
    return list(_PROVIDER_REGISTRY.get(module, {}).keys())


def _import_class(class_path: str) -> type:
    """Dynamically import a class from its full module path.

    Args:
        class_path: Full dotted path (e.g., 'dubbing.providers.whisper.WhisperTranscriptionEngine').

    Returns:
        The class object.

    Raises:
        ImportError: If the module or class cannot be found.
    """
    module_path, class_name = class_path.rsplit(".", 1)
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def _resolve_provider_class(module: str, provider_name: str) -> type:
    """Resolve a provider name to its implementation class.

    Args:
        module: Pipeline module name (e.g., 'transcription').
        provider_name: Provider name from config (e.g., 'whisper').

    Returns:
        The provider implementation class.

    Raises:
        ProviderError: If the provider name is not found in the registry.
    """
    module_registry = _PROVIDER_REGISTRY.get(module, {})
    class_path = module_registry.get(provider_name)

    if class_path is None:
        available = _get_available_providers(module)
        raise ProviderError(
            f"Provider '{provider_name}' not found for module '{module}'. "
            f"Available: {', '.join(available)}",
            module=module,
            provider_name=provider_name,
        )

    try:
        return _import_class(class_path)
    except (ImportError, AttributeError) as e:
        raise ProviderError(
            f"Provider '{provider_name}' for module '{module}' failed to initialize: {e}",
            module=module,
            provider_name=provider_name,
        ) from e


def _create_provider_instance(
    provider_class: type,
    module: str,
    provider_name: str,
    **kwargs: Any,
) -> Any:
    """Instantiate a provider class with the given arguments.

    Args:
        provider_class: The provider class to instantiate.
        module: Module name (for error messages).
        provider_name: Provider name (for error messages).
        **kwargs: Constructor arguments.

    Returns:
        Provider instance.

    Raises:
        ProviderError: If instantiation fails.
    """
    try:
        return provider_class(**kwargs)
    except Exception as e:
        raise ProviderError(
            f"Provider '{provider_name}' for module '{module}' failed to initialize: {e}",
            module=module,
            provider_name=provider_name,
        ) from e


def create_providers(
    config: FullPipelineConfig,
) -> tuple[TranscriptionEngine, TranslationEngine, VoiceSynthesizer, AudioSeparator]:
    """Create all pipeline providers based on configuration.

    Loads the appropriate implementation class for each module based on
    the provider name in config, then instantiates with proper dependencies.

    Args:
        config: Full pipeline configuration with provider settings.

    Returns:
        Tuple of (transcriber, translator, synthesizer, separator).

    Raises:
        ProviderError: If a provider name is unknown, import fails, or
            initialization fails or exceeds the 30-second timeout.
    """
    retry_policy = RetryPolicy.from_config(config.retry)
    cost_rates = config.costs

    # Resolve provider classes
    transcription_name = config.providers.transcription.name
    translation_name = config.providers.translation.name
    synthesis_name = config.providers.synthesis.name
    separation_name = config.providers.separator.name

    transcription_cls = _resolve_provider_class("transcription", transcription_name)
    translation_cls = _resolve_provider_class("translation", translation_name)
    synthesis_cls = _resolve_provider_class("synthesis", synthesis_name)
    separation_cls = _resolve_provider_class("separation", separation_name)

    # Initialize providers with timeout enforcement
    providers: list[Any] = []
    init_specs = [
        ("transcription", transcription_name, transcription_cls, {
            "config": config.providers.transcription,
            "cost_rates": cost_rates,
            "retry_policy": retry_policy,
        }),
        ("translation", translation_name, translation_cls, {
            "config": config.providers.translation,
            "cost_rates": cost_rates,
            "retry_policy": retry_policy,
        }),
        ("synthesis", synthesis_name, synthesis_cls, {
            "config": config.providers.synthesis,
            "cost_rates": cost_rates,
            "retry_policy": retry_policy,
        }),
        ("separation", separation_name, separation_cls, {
            "config": config.providers.separator,
        }),
    ]

    for module, name, cls, kwargs in init_specs:
        try:
            provider = _init_with_timeout(cls, module, name, **kwargs)
            providers.append(provider)
            logger.info("Provider '%s' initialized for module '%s'", name, module)
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(
                f"Provider '{name}' for module '{module}' failed to initialize: {e}",
                module=module,
                provider_name=name,
            ) from e

    transcriber, translator, synthesizer, separator = providers
    return transcriber, translator, synthesizer, separator


def _init_with_timeout(
    provider_class: type,
    module: str,
    provider_name: str,
    **kwargs: Any,
) -> Any:
    """Initialize a provider with a 30-second timeout.

    Args:
        provider_class: Class to instantiate.
        module: Module name for error messages.
        provider_name: Provider name for error messages.
        **kwargs: Constructor arguments.

    Returns:
        Initialized provider instance.

    Raises:
        ProviderError: On timeout or initialization failure.
    """
    import signal
    import sys
    import threading

    result: list[Any] = []
    error: list[Exception] = []

    def _init():
        try:
            instance = provider_class(**kwargs)
            result.append(instance)
        except Exception as e:
            error.append(e)

    thread = threading.Thread(target=_init, daemon=True)
    thread.start()
    thread.join(timeout=INIT_TIMEOUT_SECONDS)

    if thread.is_alive():
        raise ProviderError(
            f"Provider '{provider_name}' for module '{module}' "
            f"failed to initialize within {INIT_TIMEOUT_SECONDS} seconds",
            module=module,
            provider_name=provider_name,
        )

    if error:
        raise ProviderError(
            f"Provider '{provider_name}' for module '{module}' "
            f"failed to initialize: {error[0]}",
            module=module,
            provider_name=provider_name,
        ) from error[0]

    return result[0]

"""Abstract interfaces for provider modules.

This package defines the abstract base classes (ABCs) that all
provider implementations must conform to. Each interface declares
the methods required for its module to operate without reference
to any concrete provider.
"""

from dubbing.interfaces.separator import AudioSeparator, SeparationResult
from dubbing.interfaces.synthesizer import VoiceSynthesizer
from dubbing.interfaces.transcriber import TranscriptionEngine
from dubbing.interfaces.translator import TranslationEngine

__all__ = [
    "AudioSeparator",
    "SeparationResult",
    "TranscriptionEngine",
    "TranslationEngine",
    "VoiceSynthesizer",
]

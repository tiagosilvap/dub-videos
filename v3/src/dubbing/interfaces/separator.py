"""Abstract interface for audio separation engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SeparationResult:
    """Result of voice/background audio separation.

    Contains paths to the separated audio tracks and any
    warnings generated during the separation process.
    """

    voice_path: Path
    background_path: Path
    warnings: list[str] = field(default_factory=list)


class AudioSeparator(ABC):
    """Abstract interface for voice/background audio separation.

    Implementations of this interface separate voice from
    background audio (music, sound effects, ambient noise),
    enabling replacement of the original voice with dubbed audio.
    """

    @abstractmethod
    async def separate(
        self, audio_path: Path, output_dir: Path
    ) -> SeparationResult:
        """Separate voice from background audio.

        Args:
            audio_path: Path to input audio file.
            output_dir: Directory to write separated tracks.

        Returns:
            SeparationResult with paths to voice and background tracks.
        """
        ...

    @abstractmethod
    def estimate_cost(self, audio_duration_seconds: float) -> float:
        """Estimate cost in BRL for separating audio of given duration.

        Args:
            audio_duration_seconds: Duration of audio to separate in seconds.

        Returns:
            Estimated cost in Brazilian Reais (BRL).
            For local processing (e.g., Demucs), this may return 0.0.
        """
        ...

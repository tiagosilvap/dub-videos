"""Abstract interface for transcription engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from dubbing.models.segment import TranscriptionResult


class TranscriptionEngine(ABC):
    """Abstract interface for speech-to-text transcription.

    Implementations of this interface convert audio files into
    text segments with timestamps, preserving technical terms
    and producing structured transcription results.
    """

    @abstractmethod
    async def transcribe(
        self, audio_path: Path, language: str = "en"
    ) -> TranscriptionResult:
        """Transcribe audio file to text segments with timestamps.

        Args:
            audio_path: Path to WAV audio file.
            language: Source language code (ISO 639-1).

        Returns:
            TranscriptionResult with ordered segments and metadata.

        Raises:
            TranscriptionError: On API failure after retries.
        """
        ...

    @abstractmethod
    def estimate_cost(self, audio_duration_seconds: float) -> float:
        """Estimate cost in BRL for transcribing audio of given duration.

        Args:
            audio_duration_seconds: Duration of audio to transcribe in seconds.

        Returns:
            Estimated cost in Brazilian Reais (BRL).
        """
        ...

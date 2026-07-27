"""Abstract interface for voice synthesis engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from dubbing.models.segment import Segment


class VoiceSynthesizer(ABC):
    """Abstract interface for text-to-speech synthesis.

    Implementations of this interface generate natural-sounding
    Brazilian Portuguese speech audio from translated text segments.
    """

    @abstractmethod
    async def synthesize(
        self, segment: Segment, voice: str, output_path: Path
    ) -> Path:
        """Synthesize speech for a translated segment.

        Args:
            segment: Translated segment with text to speak.
            voice: Voice identifier (provider-specific).
            output_path: Path to write output audio file.

        Returns:
            Path to generated audio file (WAV/MP3).

        Raises:
            SynthesisError: On API failure after retries.
        """
        ...

    @abstractmethod
    def estimate_cost(self, char_count: int) -> float:
        """Estimate cost in BRL for synthesizing given character count.

        Args:
            char_count: Number of characters to synthesize.

        Returns:
            Estimated cost in Brazilian Reais (BRL).
        """
        ...

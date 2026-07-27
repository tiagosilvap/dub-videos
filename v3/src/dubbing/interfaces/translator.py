"""Abstract interface for translation engines."""

from __future__ import annotations

from abc import ABC, abstractmethod

from dubbing.models.segment import Segment


class TranslationEngine(ABC):
    """Abstract interface for contextual text translation.

    Implementations of this interface translate speech segments
    from English to Brazilian Portuguese, preserving technical
    terminology and using surrounding context for accuracy.
    """

    @abstractmethod
    async def translate(
        self,
        segment: Segment,
        context_before: list[Segment],
        context_after: list[Segment],
        glossary: dict[str, str] | None = None,
    ) -> Segment:
        """Translate a segment with surrounding context.

        Args:
            segment: Segment to translate.
            context_before: Up to 3 preceding segments for context.
            context_after: Up to 3 following segments for context.
            glossary: Term consistency mapping (english -> portuguese).

        Returns:
            New Segment with translated text, preserving timestamps.
        """
        ...

    @abstractmethod
    def estimate_cost(self, char_count: int) -> float:
        """Estimate cost in BRL for translating given character count.

        Args:
            char_count: Number of characters to translate.

        Returns:
            Estimated cost in Brazilian Reais (BRL).
        """
        ...

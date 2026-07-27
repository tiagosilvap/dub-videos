"""Pipeline state and step enum."""

from enum import Enum


class PipelineStep(Enum):
    """Ordered pipeline steps for the dubbing workflow.

    Steps are listed in execution order. The ordering is used
    for checkpoint fallback logic — when resuming, we find the
    latest step whose output files are all intact.
    """

    EXTRACTION = "extraction"
    TRANSCRIPTION = "transcription"
    SEPARATION = "separation"
    TRANSLATION = "translation"
    SYNTHESIS = "synthesis"
    SYNC = "sync"
    SUBTITLES = "subtitles"
    ASSEMBLY = "assembly"

    @classmethod
    def ordered(cls) -> list["PipelineStep"]:
        """Return pipeline steps in execution order."""
        return [
            cls.EXTRACTION,
            cls.TRANSCRIPTION,
            cls.SEPARATION,
            cls.TRANSLATION,
            cls.SYNTHESIS,
            cls.SYNC,
            cls.SUBTITLES,
            cls.ASSEMBLY,
        ]

    @property
    def order_index(self) -> int:
        """Return the zero-based index of this step in execution order."""
        return self.ordered().index(self)

    def next_step(self) -> "PipelineStep | None":
        """Return the next step in the pipeline, or None if this is the last."""
        ordered = self.ordered()
        idx = ordered.index(self)
        if idx + 1 < len(ordered):
            return ordered[idx + 1]
        return None

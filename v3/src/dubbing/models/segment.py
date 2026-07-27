"""Segment data models for the dubbing pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Segment:
    """A continuous unit of speech with timing and text.

    Represents a single segment of transcribed or translated speech,
    with defined start/end timestamps and associated text content.
    """

    id: str  # Unique segment identifier (e.g., "seg_001")
    start_ms: int  # Start time in milliseconds from audio beginning
    end_ms: int  # End time in milliseconds from audio beginning
    text: str  # Text content (source or translated)
    speaker: Optional[str] = None  # Speaker label if detected
    confidence: float = 1.0  # Transcription confidence (0.0-1.0)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate segment data after initialization."""
        if self.start_ms >= self.end_ms:
            raise ValueError(
                f"start_ms ({self.start_ms}) must be less than end_ms ({self.end_ms})"
            )
        if not self.text or not self.text.strip():
            raise ValueError("text must be non-empty")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"confidence ({self.confidence}) must be in range [0.0, 1.0]"
            )

    @property
    def duration_ms(self) -> int:
        """Duration of the segment in milliseconds."""
        return self.end_ms - self.start_ms

    @property
    def word_count(self) -> int:
        """Number of words in the segment text."""
        return len(self.text.split())


@dataclass
class TranscriptionResult:
    """Complete transcription output.

    Contains all segments from a transcription run along with
    metadata about the source audio.
    """

    source_language: str  # ISO 639-1 language code
    segments: list[Segment]  # Ordered list of segments
    total_duration_ms: int  # Total audio duration
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate transcription result after initialization."""
        if not self.source_language or not self.source_language.strip():
            raise ValueError("source_language must be non-empty")
        if self.total_duration_ms <= 0:
            raise ValueError(
                f"total_duration_ms ({self.total_duration_ms}) must be positive"
            )

    @property
    def segment_count(self) -> int:
        """Number of segments in the transcription."""
        return len(self.segments)


@dataclass
class SynthesizedSegment:
    """A segment with its generated audio.

    Represents a translated segment along with metadata about
    the synthesized audio file produced for it.
    """

    segment: Segment  # The translated segment
    audio_path: Path  # Path to synthesized audio file
    audio_duration_ms: int  # Actual duration of generated audio
    sample_rate: int  # Sample rate in Hz
    bit_depth: int  # Bit depth (16 or 24)

    def __post_init__(self) -> None:
        """Validate synthesized segment data after initialization."""
        if self.audio_duration_ms <= 0:
            raise ValueError(
                f"audio_duration_ms ({self.audio_duration_ms}) must be positive"
            )
        if self.sample_rate <= 0:
            raise ValueError(
                f"sample_rate ({self.sample_rate}) must be positive"
            )
        if self.bit_depth not in (16, 24):
            raise ValueError(
                f"bit_depth ({self.bit_depth}) must be 16 or 24"
            )

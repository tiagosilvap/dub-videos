"""Debug reporter for the dubbing pipeline.

Generates a JSON debug report with per-segment data including timestamps,
texts, durations, speed adjustments, sync offsets, tools/APIs used,
costs, errors, warnings, and retries.

Requirements: 11.1, 11.2, 11.3, 11.4, 11.5
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SegmentDebugData:
    """Debug data for a single segment.

    Attributes:
        id: Segment identifier (e.g., "seg_001").
        original_start_ms: Original start time in milliseconds.
        original_end_ms: Original end time in milliseconds.
        transcribed_text: Text from transcription.
        translated_text: Translated text (pt-BR).
        original_duration_ms: Duration of original segment.
        synthesized_duration_ms: Duration of synthesized audio.
        pause_after_ms: Pause after this segment in ms.
        speed_adjustment: Speed factor applied (1.0 = no change).
        sync_offset_ms: Synchronization offset in ms.
        tools_used: Mapping of stage name to tool/API used.
        costs: Mapping of stage to cost in BRL.
        errors: List of error messages.
        warnings: List of warning messages.
        retries: Number of retries for this segment.
    """

    id: str
    original_start_ms: int = 0
    original_end_ms: int = 0
    transcribed_text: str = ""
    translated_text: str = ""
    original_duration_ms: int = 0
    synthesized_duration_ms: int = 0
    pause_after_ms: int = 0
    speed_adjustment: float = 1.0
    sync_offset_ms: int = 0
    tools_used: dict[str, str] = field(default_factory=dict)
    costs: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    retries: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "original_start_ms": self.original_start_ms,
            "original_end_ms": self.original_end_ms,
            "transcribed_text": self.transcribed_text,
            "translated_text": self.translated_text,
            "original_duration_ms": self.original_duration_ms,
            "synthesized_duration_ms": self.synthesized_duration_ms,
            "pause_after_ms": self.pause_after_ms,
            "speed_adjustment": self.speed_adjustment,
            "sync_offset_ms": self.sync_offset_ms,
            "tools_used": self.tools_used,
            "costs": self.costs,
            "errors": self.errors,
            "warnings": self.warnings,
            "retries": self.retries,
        }


@dataclass
class DebugData:
    """Complete debug data for a pipeline run.

    Attributes:
        input_file: Name of the input video file.
        pipeline_mode: Pipeline mode ("full" or "subtitles-only").
        total_duration_ms: Total processing duration in milliseconds.
        segments: Per-segment debug data.
        total_costs: Aggregated costs (estimated and actual).
        errors: Pipeline-level errors.
        warnings: Pipeline-level warnings.
    """

    input_file: str = ""
    pipeline_mode: str = "full"
    total_duration_ms: int = 0
    segments: list[SegmentDebugData] = field(default_factory=list)
    total_costs: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "input_file": self.input_file,
            "pipeline_mode": self.pipeline_mode,
            "total_duration_ms": self.total_duration_ms,
            "segments": [seg.to_dict() for seg in self.segments],
            "total_costs": self.total_costs,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def _check_writable(output_path: Path) -> None:
    """Check if the output directory is writable.

    Raises SystemExit with exit code 1 if the directory is not writable.

    Args:
        output_path: The full path to the output file (directory is derived).
    """
    output_dir = output_path.parent

    if not output_dir.exists():
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(
                f"Error: Output directory '{output_dir}' cannot be created: {e}",
                file=sys.stderr,
            )
            raise SystemExit(1)

    if not os.access(output_dir, os.W_OK):
        print(
            f"Error: Output directory '{output_dir}' is not writable",
            file=sys.stderr,
        )
        raise SystemExit(1)


def generate_debug_report(data: DebugData, output_path: Path) -> Path:
    """Generate a debug JSON report for the pipeline run.

    Checks writability of the output directory first, then writes the
    debug data as UTF-8 encoded JSON with 4-space indentation.

    Supports partial data — whatever segments are available (even on
    failure) will be included in the report.

    Args:
        data: DebugData containing all pipeline debug information.
        output_path: Full path where the debug JSON file will be written.

    Returns:
        The path to the written debug report file.

    Raises:
        SystemExit: With exit code 1 if the output directory is not writable.
    """
    _check_writable(output_path)

    report_dict = data.to_dict()

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=4, ensure_ascii=False)

    return output_path


def get_debug_report_path(input_file: Path, output_dir: Path) -> Path:
    """Compute the debug report file path from the input filename.

    The debug JSON file is named `{input_filename_stem}_debug.json`
    and placed in the output directory.

    Args:
        input_file: Path to the input video file.
        output_dir: Directory where the debug report will be written.

    Returns:
        Path to the debug report file.
    """
    stem = input_file.stem
    return output_dir / f"{stem}_debug.json"

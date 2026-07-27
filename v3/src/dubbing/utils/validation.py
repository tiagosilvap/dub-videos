"""Input validation helpers.

Validates input files for the dubbing pipeline: checks file existence,
supported format, size limits, and audio track presence.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

# Supported input video formats
SUPPORTED_FORMATS: set[str] = {".mp4", ".mkv", ".avi", ".mov", ".webm"}

# Default maximum file size in GB
DEFAULT_MAX_SIZE_GB: int = 10


class ValidationError(Exception):
    """Raised when input validation fails.

    Attributes:
        message: Human-readable error description.
    """

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


def validate_input_file(path: Path, max_size_gb: int = DEFAULT_MAX_SIZE_GB) -> None:
    """Validate an input video file for processing.

    Checks:
    1. File exists
    2. File has a supported format extension
    3. File size is within limits

    Args:
        path: Path to the input video file.
        max_size_gb: Maximum allowed file size in gigabytes.

    Raises:
        ValidationError: If any validation check fails.
    """
    # Check file exists
    if not path.exists():
        raise ValidationError(f"Input file not found: {path}")

    if not path.is_file():
        raise ValidationError(f"Input path is not a file: {path}")

    # Check supported format
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        supported_list = ", ".join(sorted(ext.upper().lstrip(".") for ext in SUPPORTED_FORMATS))
        raise ValidationError(
            f"Unsupported input format '{suffix}'. "
            f"Supported formats: {supported_list}"
        )

    # Check file size
    file_size_bytes = path.stat().st_size
    max_size_bytes = max_size_gb * 1024 * 1024 * 1024

    if file_size_bytes > max_size_bytes:
        file_size_gb = file_size_bytes / (1024 * 1024 * 1024)
        raise ValidationError(
            f"Input file exceeds the {max_size_gb} GB size limit. "
            f"File size: {file_size_gb:.2f} GB"
        )


def validate_has_audio_track(path: Path) -> None:
    """Validate that a video file contains at least one audio track.

    Uses ffprobe to inspect the file for audio streams.

    Args:
        path: Path to the input video file.

    Raises:
        ValidationError: If the file has no audio track or ffprobe fails.
    """
    if not path.exists():
        raise ValidationError(f"Input file not found: {path}")

    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_streams",
                "-select_streams", "a",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except FileNotFoundError:
        raise ValidationError(
            "ffprobe not found. Please install FFmpeg to validate audio tracks."
        )
    except subprocess.TimeoutExpired:
        raise ValidationError(
            f"Timeout while probing file for audio tracks: {path}"
        )

    if result.returncode != 0:
        raise ValidationError(
            f"ffprobe failed to analyze file: {path}. "
            f"Error: {result.stderr.strip() or 'unknown error'}"
        )

    try:
        probe_data = json.loads(result.stdout)
    except (json.JSONDecodeError, ValueError):
        raise ValidationError(
            f"Failed to parse ffprobe output for: {path}"
        )

    streams = probe_data.get("streams", [])
    if not streams:
        raise ValidationError(
            f"Input video file does not contain an audio track: {path}"
        )

    logger.debug(
        "Found %d audio stream(s) in %s",
        len(streams),
        path.name,
    )

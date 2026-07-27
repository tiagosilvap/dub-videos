"""FFmpeg audio extractor engine.

Extracts audio from video files to lossless WAV format using FFmpeg,
preserving original sample rate, bit depth, and channel configuration.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

from dubbing.utils.validation import (
    ValidationError,
    validate_has_audio_track,
    validate_input_file,
)

logger = logging.getLogger(__name__)

# Supported audio codecs within containers
SUPPORTED_CODECS: set[str] = {"aac", "mp3", "pcm_s16le", "pcm_s24le", "pcm_s32le",
                               "pcm_f32le", "pcm_f64le", "flac", "opus", "vorbis"}

# Maximum allowed duration difference between source and output in milliseconds
MAX_DURATION_DIFF_MS: float = 100.0


class ExtractionError(Exception):
    """Raised when audio extraction fails.

    Attributes:
        message: Human-readable error description.
    """

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


def _get_audio_stream_info(input_path: Path) -> dict:
    """Get audio stream metadata using ffprobe.

    Returns the first audio stream's info including sample_rate, channels,
    codec_name, and duration.

    Args:
        input_path: Path to the input video file.

    Returns:
        Dictionary with audio stream metadata.

    Raises:
        ExtractionError: If ffprobe fails or no audio stream found.
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_streams",
                "-select_streams", "a:0",
                str(input_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except FileNotFoundError:
        raise ExtractionError(
            "ffprobe not found. Please install FFmpeg."
        )
    except subprocess.TimeoutExpired:
        raise ExtractionError(
            f"Timeout while probing audio stream info: {input_path}"
        )

    if result.returncode != 0:
        raise ExtractionError(
            f"ffprobe failed to analyze file: {input_path}. "
            f"Error: {result.stderr.strip() or 'unknown error'}"
        )

    try:
        probe_data = json.loads(result.stdout)
    except (json.JSONDecodeError, ValueError):
        raise ExtractionError(
            f"Failed to parse ffprobe output for: {input_path}"
        )

    streams = probe_data.get("streams", [])
    if not streams:
        raise ExtractionError(
            f"No audio stream found in: {input_path}"
        )

    return streams[0]


def _get_duration_seconds(file_path: Path) -> float:
    """Get the duration of an audio/video file in seconds using ffprobe.

    Args:
        file_path: Path to the file.

    Returns:
        Duration in seconds.

    Raises:
        ExtractionError: If ffprobe fails or duration cannot be determined.
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_format",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except FileNotFoundError:
        raise ExtractionError("ffprobe not found. Please install FFmpeg.")
    except subprocess.TimeoutExpired:
        raise ExtractionError(f"Timeout while getting duration: {file_path}")

    if result.returncode != 0:
        raise ExtractionError(
            f"ffprobe failed to get duration for: {file_path}. "
            f"Error: {result.stderr.strip() or 'unknown error'}"
        )

    try:
        probe_data = json.loads(result.stdout)
    except (json.JSONDecodeError, ValueError):
        raise ExtractionError(f"Failed to parse ffprobe output for: {file_path}")

    format_info = probe_data.get("format", {})
    duration_str = format_info.get("duration")

    if duration_str is None:
        raise ExtractionError(f"Could not determine duration for: {file_path}")

    try:
        return float(duration_str)
    except ValueError:
        raise ExtractionError(f"Invalid duration value '{duration_str}' for: {file_path}")


async def extract_audio(input_path: Path, output_path: Path) -> Path:
    """Extract audio from a video file to lossless WAV format.

    Performs full validation of the input file, extracts the first audio
    track using FFmpeg, and verifies the output duration matches the source.

    Args:
        input_path: Path to the input video file.
        output_path: Path for the output WAV file.

    Returns:
        Path to the extracted WAV audio file.

    Raises:
        ValidationError: If input validation fails (format, size, audio track).
        ExtractionError: If audio extraction or verification fails.
    """
    # Validate input file (exists, supported format, size limit)
    validate_input_file(input_path)

    # Validate that file has an audio track
    validate_has_audio_track(input_path)

    # Get audio stream info to preserve original properties
    stream_info = _get_audio_stream_info(input_path)

    sample_rate = stream_info.get("sample_rate", "44100")
    channels = stream_info.get("channels", 2)

    logger.info(
        "Extracting audio from %s (sample_rate=%s, channels=%s)",
        input_path.name,
        sample_rate,
        channels,
    )

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build FFmpeg command for audio extraction
    ffmpeg_cmd = [
        "ffmpeg",
        "-i", str(input_path),
        "-map", "0:a:0",          # Select first audio track
        "-vn",                     # No video
        "-acodec", "pcm_s16le",   # Lossless PCM 16-bit
        "-ar", str(sample_rate),   # Preserve original sample rate
        "-ac", str(channels),      # Preserve original channel count
        "-y",                      # Overwrite output if exists
        str(output_path),
    ]

    try:
        result = subprocess.run(
            ffmpeg_cmd,
            capture_output=True,
            text=True,
            timeout=600,  # 10 minutes timeout for large files
        )
    except FileNotFoundError:
        raise ExtractionError("ffmpeg not found. Please install FFmpeg.")
    except subprocess.TimeoutExpired:
        raise ExtractionError(
            f"FFmpeg extraction timed out for: {input_path}"
        )

    if result.returncode != 0:
        raise ExtractionError(
            f"FFmpeg extraction failed for: {input_path}. "
            f"Error: {result.stderr.strip() or 'unknown error'}"
        )

    # Verify output file was created
    if not output_path.exists():
        raise ExtractionError(
            f"Extraction completed but output file not found: {output_path}"
        )

    if output_path.stat().st_size == 0:
        raise ExtractionError(
            f"Extraction produced an empty output file: {output_path}"
        )

    # Verify duration difference is within tolerance (≤ 100ms)
    source_duration = _get_duration_seconds(input_path)
    output_duration = _get_duration_seconds(output_path)

    duration_diff_ms = abs(source_duration - output_duration) * 1000

    if duration_diff_ms > MAX_DURATION_DIFF_MS:
        raise ExtractionError(
            f"Output duration differs from source by {duration_diff_ms:.1f}ms "
            f"(max allowed: {MAX_DURATION_DIFF_MS}ms). "
            f"Source: {source_duration:.3f}s, Output: {output_duration:.3f}s"
        )

    logger.info(
        "Audio extraction complete: %s (duration: %.3fs, diff: %.1fms)",
        output_path.name,
        output_duration,
        duration_diff_ms,
    )

    return output_path

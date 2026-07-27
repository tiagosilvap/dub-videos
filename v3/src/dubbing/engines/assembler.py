"""FFmpeg video assembler engine.

Assembles the final dubbed video by mixing synthesized voice with
background audio and muxing with the original video stream. Supports
optional subtitle embedding and handles duration mismatches.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


class AssemblyError(Exception):
    """Raised when video assembly fails.

    Attributes:
        message: Human-readable error description.
        reason: Specific failure reason category.
    """

    def __init__(self, message: str, reason: str = "unknown"):
        self.message = message
        self.reason = reason
        super().__init__(message)


@dataclass
class AssemblyConfig:
    """Configuration for the video assembly process."""

    output_format: str = "mp4"
    audio_codec: str = "aac"
    audio_bitrate: str = "128k"
    audio_sample_rate: int = 48000
    audio_channels: int = 2
    background_attenuation_db: int = -6
    embed_subtitles: bool = True


@dataclass
class AssemblyResult:
    """Result of video assembly."""

    output_path: Path
    video_duration_ms: float
    audio_duration_ms: float
    drift_ms: float
    warnings: list[str] = field(default_factory=list)


def _get_duration_seconds(file_path: Path) -> float:
    """Get the duration of a media file in seconds using ffprobe.

    Args:
        file_path: Path to the media file.

    Returns:
        Duration in seconds.

    Raises:
        AssemblyError: If ffprobe fails or duration cannot be determined.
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
        raise AssemblyError(
            "ffprobe not found. Please install FFmpeg.",
            reason="missing_dependency",
        )
    except subprocess.TimeoutExpired:
        raise AssemblyError(
            f"Timeout while probing duration: {file_path}",
            reason="timeout",
        )

    if result.returncode != 0:
        raise AssemblyError(
            f"ffprobe failed for: {file_path}. Error: {result.stderr.strip() or 'unknown'}",
            reason="probe_failure",
        )

    try:
        probe_data = json.loads(result.stdout)
    except (json.JSONDecodeError, ValueError):
        raise AssemblyError(
            f"Failed to parse ffprobe output for: {file_path}",
            reason="parse_failure",
        )

    format_info = probe_data.get("format", {})
    duration_str = format_info.get("duration")

    if duration_str is None:
        raise AssemblyError(
            f"Could not determine duration for: {file_path}",
            reason="no_duration",
        )

    try:
        return float(duration_str)
    except ValueError:
        raise AssemblyError(
            f"Invalid duration value '{duration_str}' for: {file_path}",
            reason="invalid_duration",
        )


def _get_video_stream_info(input_path: Path) -> dict:
    """Get video stream metadata using ffprobe.

    Returns:
        Dictionary with video stream metadata (codec_name, width, height, r_frame_rate).

    Raises:
        AssemblyError: If ffprobe fails or no video stream found.
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_streams",
                "-select_streams", "v:0",
                str(input_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except FileNotFoundError:
        raise AssemblyError(
            "ffprobe not found. Please install FFmpeg.",
            reason="missing_dependency",
        )
    except subprocess.TimeoutExpired:
        raise AssemblyError(
            f"Timeout while probing video stream: {input_path}",
            reason="timeout",
        )

    if result.returncode != 0:
        raise AssemblyError(
            f"ffprobe failed for: {input_path}. Error: {result.stderr.strip() or 'unknown'}",
            reason="probe_failure",
        )

    try:
        probe_data = json.loads(result.stdout)
    except (json.JSONDecodeError, ValueError):
        raise AssemblyError(
            f"Failed to parse ffprobe output for: {input_path}",
            reason="parse_failure",
        )

    streams = probe_data.get("streams", [])
    if not streams:
        raise AssemblyError(
            f"No video stream found in: {input_path}",
            reason="no_video_stream",
        )

    return streams[0]


def _build_audio_filter(
    background_attenuation_db: int,
    voice_duration: float,
    background_duration: float,
    video_duration: float,
) -> tuple[str, list[str]]:
    """Build FFmpeg audio filter graph for mixing voice and background.

    The voice is kept at 0 dB, the background is attenuated by the configured amount.
    Both are padded/trimmed to match the video duration, then mixed together.

    Args:
        background_attenuation_db: Attenuation to apply to background (negative value).
        voice_duration: Duration of voice audio in seconds.
        background_duration: Duration of background audio in seconds.
        video_duration: Duration of original video in seconds.

    Returns:
        Tuple of (filter_complex string, output pad names).
    """
    target_duration_ms = int(video_duration * 1000)

    # Voice: pad if shorter, trim if longer than video
    voice_filter = f"[1:a]apad=whole_dur={video_duration},atrim=0:{video_duration},asetpts=PTS-STARTPTS[voice]"

    # Background: apply volume, pad if shorter, trim if longer
    bg_filter = (
        f"[2:a]volume={background_attenuation_db}dB,"
        f"apad=whole_dur={video_duration},"
        f"atrim=0:{video_duration},"
        f"asetpts=PTS-STARTPTS[bg]"
    )

    # Mix the two audio streams
    mix_filter = "[voice][bg]amix=inputs=2:duration=first:dropout_transition=0[mixed]"

    filter_complex = f"{voice_filter};{bg_filter};{mix_filter}"

    return filter_complex, ["[mixed]"]


def _build_ffmpeg_command(
    input_video: Path,
    voice_audio: Path,
    background_audio: Path,
    output_path: Path,
    config: AssemblyConfig,
    srt_path: Path | None = None,
    video_duration: float = 0.0,
) -> list[str]:
    """Build the complete FFmpeg command for video assembly.

    Args:
        input_video: Path to the original video file.
        voice_audio: Path to synthesized voice audio.
        background_audio: Path to separated background audio.
        output_path: Path for the output video file.
        config: Assembly configuration.
        srt_path: Optional path to SRT subtitle file.
        video_duration: Duration of the video in seconds.

    Returns:
        List of command arguments for subprocess.
    """
    voice_duration = _get_duration_seconds(voice_audio)
    bg_duration = _get_duration_seconds(background_audio)

    filter_complex, _ = _build_audio_filter(
        background_attenuation_db=config.background_attenuation_db,
        voice_duration=voice_duration,
        background_duration=bg_duration,
        video_duration=video_duration,
    )

    cmd = [
        "ffmpeg",
        "-i", str(input_video),        # Input 0: video
        "-i", str(voice_audio),         # Input 1: voice
        "-i", str(background_audio),    # Input 2: background
    ]

    # Add subtitle input if provided and enabled
    if srt_path and config.embed_subtitles:
        cmd.extend(["-i", str(srt_path)])  # Input 3: subtitles

    # Filter complex for audio mixing
    cmd.extend(["-filter_complex", filter_complex])

    # Map video stream (copy, no re-encoding)
    cmd.extend(["-map", "0:v:0"])

    # Map mixed audio output
    cmd.extend(["-map", "[mixed]"])

    # Map subtitle stream if provided
    if srt_path and config.embed_subtitles:
        cmd.extend(["-map", "3:s:0"])

    # Video codec: copy (preserve original)
    cmd.extend(["-c:v", "copy"])

    # Audio codec: AAC with configured settings
    cmd.extend([
        "-c:a", config.audio_codec,
        "-b:a", config.audio_bitrate,
        "-ar", str(config.audio_sample_rate),
        "-ac", str(config.audio_channels),
    ])

    # Subtitle codec if subtitles are present
    if srt_path and config.embed_subtitles:
        cmd.extend([
            "-c:s", "mov_text",
            "-disposition:s:0", "default",
        ])

    # Output format
    cmd.extend([
        "-movflags", "+faststart",
        "-y",  # Overwrite output
        str(output_path),
    ])

    return cmd


async def assemble_video(
    input_video: Path,
    voice_audio: Path,
    background_audio: Path,
    output_path: Path,
    config: AssemblyConfig | None = None,
    srt_path: Path | None = None,
) -> AssemblyResult:
    """Assemble the final dubbed video from all processed components.

    Mixes the synthesized voice (0 dB) with background audio (attenuated),
    preserves the original video stream without re-encoding, and optionally
    embeds SRT subtitles.

    Args:
        input_video: Path to the original video file.
        voice_audio: Path to the synthesized voice audio file.
        background_audio: Path to the separated background audio file.
        output_path: Path for the output video file.
        config: Assembly configuration (uses defaults if None).
        srt_path: Optional path to SRT subtitle file for embedding.

    Returns:
        AssemblyResult with output path, durations, and any warnings.

    Raises:
        AssemblyError: If assembly fails. Partial output is removed on failure.
    """
    if config is None:
        config = AssemblyConfig()

    warnings: list[str] = []

    # Validate inputs exist
    for path, name in [
        (input_video, "input video"),
        (voice_audio, "voice audio"),
        (background_audio, "background audio"),
    ]:
        if not path.exists():
            raise AssemblyError(
                f"Input file not found: {path} ({name})",
                reason="missing_input",
            )

    if srt_path and config.embed_subtitles and not srt_path.exists():
        raise AssemblyError(
            f"Subtitle file not found: {srt_path}",
            reason="missing_input",
        )

    # Get video duration
    video_duration = _get_duration_seconds(input_video)

    # Check duration mismatch for voice audio
    voice_duration = _get_duration_seconds(voice_audio)
    duration_diff_ms = abs(voice_duration - video_duration) * 1000

    if duration_diff_ms > 500:
        action = "padded" if voice_duration < video_duration else "trimmed"
        warning_msg = (
            f"Voice audio duration ({voice_duration:.3f}s) differs from video "
            f"duration ({video_duration:.3f}s) by {duration_diff_ms:.0f}ms. "
            f"Audio will be {action} to match video duration."
        )
        warnings.append(warning_msg)
        logger.warning(warning_msg)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build and execute FFmpeg command
    ffmpeg_cmd = _build_ffmpeg_command(
        input_video=input_video,
        voice_audio=voice_audio,
        background_audio=background_audio,
        output_path=output_path,
        config=config,
        srt_path=srt_path,
        video_duration=video_duration,
    )

    logger.info("Assembling video: %s", output_path.name)
    logger.debug("FFmpeg command: %s", " ".join(ffmpeg_cmd))

    try:
        result = subprocess.run(
            ffmpeg_cmd,
            capture_output=True,
            text=True,
            timeout=1800,  # 30 minutes timeout for large videos
        )
    except FileNotFoundError:
        _cleanup_partial_output(output_path)
        raise AssemblyError(
            "ffmpeg not found. Please install FFmpeg.",
            reason="missing_dependency",
        )
    except subprocess.TimeoutExpired:
        _cleanup_partial_output(output_path)
        raise AssemblyError(
            f"FFmpeg assembly timed out for: {input_video}",
            reason="timeout",
        )

    if result.returncode != 0:
        _cleanup_partial_output(output_path)
        stderr_msg = result.stderr.strip() if result.stderr else "unknown error"
        # Determine specific failure reason from stderr
        reason = _classify_error(stderr_msg)
        raise AssemblyError(
            f"FFmpeg assembly failed: {stderr_msg}",
            reason=reason,
        )

    # Verify output was created
    if not output_path.exists() or output_path.stat().st_size == 0:
        _cleanup_partial_output(output_path)
        raise AssemblyError(
            f"Assembly completed but output file is missing or empty: {output_path}",
            reason="empty_output",
        )

    # Verify A/V sync drift
    output_duration = _get_duration_seconds(output_path)
    drift_ms = abs(output_duration - video_duration) * 1000

    if drift_ms > 100:
        warnings.append(
            f"A/V sync drift detected: {drift_ms:.1f}ms (max allowed: 100ms)"
        )
        logger.warning("A/V sync drift: %.1fms exceeds 100ms threshold", drift_ms)

    logger.info(
        "Video assembly complete: %s (duration: %.3fs, drift: %.1fms)",
        output_path.name,
        output_duration,
        drift_ms,
    )

    return AssemblyResult(
        output_path=output_path,
        video_duration_ms=video_duration * 1000,
        audio_duration_ms=output_duration * 1000,
        drift_ms=drift_ms,
        warnings=warnings,
    )


def _cleanup_partial_output(output_path: Path) -> None:
    """Remove partial output file on failure.

    Args:
        output_path: Path to the potentially incomplete output file.
    """
    try:
        if output_path.exists():
            output_path.unlink()
            logger.info("Removed partial output file: %s", output_path)
    except OSError as e:
        logger.warning("Failed to remove partial output %s: %s", output_path, e)


def _classify_error(stderr: str) -> str:
    """Classify FFmpeg error from stderr to determine failure reason.

    Args:
        stderr: FFmpeg stderr output.

    Returns:
        A reason string categorizing the failure.
    """
    stderr_lower = stderr.lower()

    if "no space left on device" in stderr_lower:
        return "insufficient_disk_space"
    elif "codec not currently supported" in stderr_lower or "codec" in stderr_lower and "not found" in stderr_lower:
        return "codec_incompatibility"
    elif "invalid data found" in stderr_lower or "corrupt" in stderr_lower:
        return "corrupted_input"
    elif "permission denied" in stderr_lower:
        return "permission_denied"
    elif "no such file" in stderr_lower:
        return "missing_input"

    return "ffmpeg_error"

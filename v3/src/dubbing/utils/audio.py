"""Audio processing utilities (pydub/librosa wrappers).

Provides functions for speed adjustment, silence detection, and audio
metadata retrieval using pydub and librosa.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pydub import AudioSegment
from pydub.silence import detect_silence as _pydub_detect_silence

logger = logging.getLogger(__name__)


def adjust_speed(
    audio_path: Path,
    speed_factor: float,
    output_path: Path,
) -> Path:
    """Adjust the playback speed of an audio file.

    Uses pydub to change the frame rate, effectively speeding up or
    slowing down the audio without pitch correction.

    Args:
        audio_path: Path to the input audio file (WAV, MP3, etc.).
        speed_factor: Speed multiplier (e.g., 1.25 for 25% faster,
            0.8 for 20% slower). Must be > 0.
        output_path: Path where the adjusted audio will be written.

    Returns:
        The output_path where the adjusted audio was saved.

    Raises:
        ValueError: If speed_factor is not positive.
        FileNotFoundError: If audio_path does not exist.
    """
    if speed_factor <= 0:
        raise ValueError(f"speed_factor must be positive, got {speed_factor}")

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Load audio
    audio = AudioSegment.from_file(str(audio_path))

    # Adjust speed by changing frame rate then converting back
    # This changes pitch as well (acceptable for sync adjustments within 1.25x)
    adjusted_frame_rate = int(audio.frame_rate * speed_factor)
    speed_adjusted = audio._spawn(
        audio.raw_data,
        overrides={"frame_rate": adjusted_frame_rate},
    )
    # Convert back to standard frame rate to preserve compatibility
    speed_adjusted = speed_adjusted.set_frame_rate(audio.frame_rate)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Export
    output_format = output_path.suffix.lstrip(".") or "wav"
    speed_adjusted.export(str(output_path), format=output_format)

    logger.debug(
        "Adjusted speed of %s by factor %.2f -> %s",
        audio_path.name,
        speed_factor,
        output_path.name,
    )

    return output_path


def detect_silence(
    audio_path: Path,
    min_silence_ms: int = 300,
    silence_thresh_db: int = -40,
) -> list[tuple[int, int]]:
    """Detect silence regions in an audio file.

    Uses pydub's silence detection to find regions where the audio
    level is below the specified threshold for at least the minimum
    duration.

    Args:
        audio_path: Path to the input audio file.
        min_silence_ms: Minimum silence duration in milliseconds to detect.
        silence_thresh_db: Silence threshold in dBFS (signals below this
            level are considered silence).

    Returns:
        List of (start_ms, end_ms) tuples for each detected silence region.

    Raises:
        FileNotFoundError: If audio_path does not exist.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    audio = AudioSegment.from_file(str(audio_path))

    # pydub's detect_silence returns [(start, end), ...] in ms
    silence_ranges = _pydub_detect_silence(
        audio,
        min_silence_len=min_silence_ms,
        silence_thresh=silence_thresh_db,
    )

    return silence_ranges


def get_audio_duration_ms(audio_path: Path) -> int:
    """Get the duration of an audio file in milliseconds.

    Args:
        audio_path: Path to the audio file.

    Returns:
        Duration in milliseconds.

    Raises:
        FileNotFoundError: If audio_path does not exist.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    audio = AudioSegment.from_file(str(audio_path))
    return len(audio)


def get_audio_info(audio_path: Path) -> dict:
    """Get metadata about an audio file.

    Args:
        audio_path: Path to the audio file.

    Returns:
        Dictionary with keys:
        - sample_rate: Sample rate in Hz
        - bit_depth: Bit depth (sample width in bits)
        - channels: Number of audio channels
        - duration_ms: Duration in milliseconds

    Raises:
        FileNotFoundError: If audio_path does not exist.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    audio = AudioSegment.from_file(str(audio_path))

    return {
        "sample_rate": audio.frame_rate,
        "bit_depth": audio.sample_width * 8,
        "channels": audio.channels,
        "duration_ms": len(audio),
    }

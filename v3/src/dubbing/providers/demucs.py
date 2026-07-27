"""Demucs audio separation provider implementation.

Runs Meta's Demucs (htdemucs model) as a subprocess to separate
voice from background audio. No API cost — runs locally.
"""

from __future__ import annotations

import logging
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import numpy as np

from dubbing.config import SeparatorConfig
from dubbing.interfaces.separator import AudioSeparator, SeparationResult

logger = logging.getLogger("dubbing.separator")


def _rms_energy(samples: np.ndarray) -> float:
    """Calculate RMS energy of audio samples.

    Returns RMS in linear scale. Returns 0.0 for empty/silent signals.
    """
    if len(samples) == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


def _amplitude_to_db(amplitude: float) -> float:
    """Convert linear amplitude to dB scale.

    Returns -infinity for zero amplitude (represented as -100.0).
    """
    if amplitude <= 0.0:
        return -100.0
    return 20.0 * np.log10(amplitude)


def _read_wav_samples(wav_path: Path) -> tuple[np.ndarray, int, int, int]:
    """Read WAV file and return (samples_array, sample_rate, sample_width, n_channels).

    Samples are returned as a flat numpy array of integers.
    """
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_data = wf.readframes(n_frames)

    # Convert raw bytes to numpy array
    if sample_width == 1:
        # 8-bit unsigned
        samples = np.frombuffer(raw_data, dtype=np.uint8).astype(np.float64) - 128.0
    elif sample_width == 2:
        # 16-bit signed
        samples = np.frombuffer(raw_data, dtype=np.int16).astype(np.float64)
    elif sample_width == 3:
        # 24-bit signed — unpack manually
        n_samples = len(raw_data) // 3
        samples = np.zeros(n_samples, dtype=np.float64)
        for i in range(n_samples):
            b = raw_data[i * 3 : i * 3 + 3]
            value = struct.unpack("<i", b + (b"\xff" if b[2] & 0x80 else b"\x00"))[0]
            samples[i] = float(value)
    elif sample_width == 4:
        # 32-bit signed
        samples = np.frombuffer(raw_data, dtype=np.int32).astype(np.float64)
    else:
        samples = np.frombuffer(raw_data, dtype=np.int16).astype(np.float64)

    return samples, sample_rate, sample_width, n_channels


def _check_voice_activity(voice_samples: np.ndarray, sample_rate: int) -> bool:
    """Check if voice track has any detectable activity.

    Returns True if the voice track has non-trivial energy, False if silent.
    Uses an RMS threshold relative to 16-bit range.
    """
    if len(voice_samples) == 0:
        return False
    rms = _rms_energy(voice_samples)
    # Threshold: below -60 dB relative to full scale is considered silence
    # For 16-bit: full scale = 32768, -60 dB = ~32.7
    threshold = 32768.0 * (10.0 ** (-60.0 / 20.0))
    return rms > threshold


def _check_separation_quality(
    voice_samples: np.ndarray,
    background_samples: np.ndarray,
    sample_rate: int,
    window_ms: int = 500,
) -> list[str]:
    """Check voice-to-background ratio per window and return warnings.

    Logs a warning for any 500ms window where the voice-to-background
    ratio is less than 3 dB, indicating poor separability.
    """
    warnings: list[str] = []
    window_size = int(sample_rate * window_ms / 1000.0)

    if window_size <= 0:
        return warnings

    n_samples = min(len(voice_samples), len(background_samples))
    if n_samples == 0:
        return warnings

    for start in range(0, n_samples, window_size):
        end = min(start + window_size, n_samples)
        voice_window = voice_samples[start:end]
        bg_window = background_samples[start:end]

        voice_rms = _rms_energy(voice_window)
        bg_rms = _rms_energy(bg_window)

        if bg_rms <= 0.0:
            continue

        ratio_db = _amplitude_to_db(voice_rms) - _amplitude_to_db(bg_rms)

        if ratio_db < 3.0:
            start_ms = int(start / sample_rate * 1000)
            end_ms = int(end / sample_rate * 1000)
            msg = (
                f"Poor voice-to-background ratio ({ratio_db:.1f} dB < 3 dB) "
                f"in window {start_ms}ms-{end_ms}ms"
            )
            warnings.append(msg)
            logger.warning(msg)

    return warnings


class DemucsAudioSeparator(AudioSeparator):
    """Audio separator using Meta's Demucs (htdemucs model).

    Runs Demucs as a subprocess to separate vocals from accompaniment.
    No API cost — all processing is local.
    """

    def __init__(self, config: SeparatorConfig) -> None:
        """Initialize Demucs separator with configuration.

        Args:
            config: SeparatorConfig with model name and device.
        """
        self.model = config.model
        self.device = config.device

    async def separate(
        self, audio_path: Path, output_dir: Path
    ) -> SeparationResult:
        """Separate voice from background audio using Demucs.

        Runs Demucs subprocess with --two-stems vocals mode.
        After separation:
        - Moves vocals.wav → voice track
        - Moves no_vocals.wav → background track
        - Checks voice-to-background ratio per 500ms window
        - If no voice activity detected, outputs original as background

        Args:
            audio_path: Path to input audio file.
            output_dir: Directory to write separated tracks.

        Returns:
            SeparationResult with paths to voice and background tracks.

        Raises:
            RuntimeError: If Demucs subprocess fails.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Define final output paths
        voice_output = output_dir / "voice.wav"
        background_output = output_dir / "background.wav"

        # Run Demucs subprocess
        filename_stem = audio_path.stem
        cmd = [
            "python",
            "-m",
            "demucs",
            "--two-stems",
            "vocals",
            "-d",
            self.device,
            "-n",
            self.model,
            "-o",
            str(output_dir),
            str(audio_path),
        ]

        logger.info(f"Running Demucs separation: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            error_msg = (
                f"Demucs separation failed with exit code {e.returncode}. "
                f"stderr: {e.stderr.strip()}"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

        # Demucs outputs to: {output_dir}/{model}/{filename}/vocals.wav and no_vocals.wav
        demucs_output_dir = output_dir / self.model / filename_stem
        vocals_path = demucs_output_dir / "vocals.wav"
        no_vocals_path = demucs_output_dir / "no_vocals.wav"

        # Verify output files exist and are non-empty
        if not vocals_path.exists() or vocals_path.stat().st_size == 0:
            raise RuntimeError(
                f"Demucs did not produce vocals output at {vocals_path}"
            )
        if not no_vocals_path.exists() or no_vocals_path.stat().st_size == 0:
            raise RuntimeError(
                f"Demucs did not produce no_vocals output at {no_vocals_path}"
            )

        # Move files to final output locations
        shutil.move(str(vocals_path), str(voice_output))
        shutil.move(str(no_vocals_path), str(background_output))

        # Clean up Demucs intermediate directory
        demucs_model_dir = output_dir / self.model
        if demucs_model_dir.exists():
            shutil.rmtree(demucs_model_dir, ignore_errors=True)

        # Read audio samples for quality checks
        warnings: list[str] = []
        try:
            voice_samples, sample_rate, _, _ = _read_wav_samples(voice_output)
            bg_samples, _, _, _ = _read_wav_samples(background_output)

            # Check for no voice activity
            if not _check_voice_activity(voice_samples, sample_rate):
                logger.warning(
                    "No voice activity detected in separated voice track. "
                    "Outputting original audio as background."
                )
                warnings.append(
                    "No voice activity detected — original audio used as background"
                )
                # Copy original audio as background, create silent voice track
                shutil.copy2(str(audio_path), str(background_output))
                # Create a silent WAV with same properties
                _create_silent_wav(voice_output, sample_rate, len(voice_samples))
            else:
                # Check separation quality per 500ms window
                quality_warnings = _check_separation_quality(
                    voice_samples, bg_samples, sample_rate, window_ms=500
                )
                warnings.extend(quality_warnings)

        except Exception as e:
            warn_msg = f"Could not perform quality checks on separated audio: {e}"
            logger.warning(warn_msg)
            warnings.append(warn_msg)

        return SeparationResult(
            voice_path=voice_output,
            background_path=background_output,
            warnings=warnings,
        )

    def estimate_cost(self, audio_duration_seconds: float) -> float:
        """Estimate cost for audio separation.

        Demucs runs locally — no API cost.

        Args:
            audio_duration_seconds: Duration of audio to separate.

        Returns:
            Always returns 0.0 (local processing).
        """
        return 0.0


def _create_silent_wav(
    output_path: Path, sample_rate: int, n_samples: int
) -> None:
    """Create a silent WAV file with specified properties.

    Args:
        output_path: Path to write the silent WAV file.
        sample_rate: Sample rate in Hz.
        n_samples: Number of samples (determines duration).
    """
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        # Write silence (zeros)
        silent_data = b"\x00\x00" * n_samples
        wf.writeframes(silent_data)

"""Unit tests for the Demucs audio separation provider."""

import shutil
import struct
import subprocess
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from dubbing.config import SeparatorConfig
from dubbing.interfaces.separator import SeparationResult
from dubbing.providers.demucs import (
    DemucsAudioSeparator,
    _amplitude_to_db,
    _check_separation_quality,
    _check_voice_activity,
    _create_silent_wav,
    _read_wav_samples,
    _rms_energy,
)


@pytest.fixture
def default_config():
    """Default separator config."""
    return SeparatorConfig(name="demucs", model="htdemucs", device="cpu")


@pytest.fixture
def separator(default_config):
    """Demucs separator instance with default config."""
    return DemucsAudioSeparator(default_config)


@pytest.fixture
def tmp_audio_dir(tmp_path):
    """Create temporary directory structure for testing."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    return input_dir, output_dir


def _create_test_wav(path: Path, sample_rate: int = 44100, duration_s: float = 1.0,
                     amplitude: int = 10000, n_channels: int = 1) -> Path:
    """Create a test WAV file with a sine wave at given amplitude."""
    n_frames = int(sample_rate * duration_s)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        # Generate sine wave
        t = np.linspace(0, duration_s, n_frames, endpoint=False)
        samples = (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
        if n_channels > 1:
            # Interleave channels
            multi = np.column_stack([samples] * n_channels).flatten().astype(np.int16)
            wf.writeframes(multi.tobytes())
        else:
            wf.writeframes(samples.tobytes())
    return path


def _create_silent_test_wav(path: Path, sample_rate: int = 44100,
                            duration_s: float = 1.0) -> Path:
    """Create a silent WAV file."""
    n_frames = int(sample_rate * duration_s)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return path


class TestRmsEnergy:
    def test_silent_signal_returns_zero(self):
        samples = np.zeros(1000, dtype=np.float64)
        assert _rms_energy(samples) == 0.0

    def test_empty_signal_returns_zero(self):
        samples = np.array([], dtype=np.float64)
        assert _rms_energy(samples) == 0.0

    def test_constant_signal(self):
        samples = np.full(1000, 100.0, dtype=np.float64)
        assert abs(_rms_energy(samples) - 100.0) < 0.01

    def test_sine_wave(self):
        # RMS of sine wave = amplitude / sqrt(2)
        amplitude = 1000.0
        t = np.linspace(0, 1, 44100, endpoint=False)
        samples = amplitude * np.sin(2 * np.pi * 440 * t)
        expected_rms = amplitude / np.sqrt(2)
        assert abs(_rms_energy(samples) - expected_rms) < 1.0


class TestAmplitudeToDb:
    def test_zero_amplitude_returns_minus_100(self):
        assert _amplitude_to_db(0.0) == -100.0

    def test_negative_amplitude_returns_minus_100(self):
        assert _amplitude_to_db(-1.0) == -100.0

    def test_unit_amplitude_returns_zero_db(self):
        assert abs(_amplitude_to_db(1.0) - 0.0) < 0.01

    def test_known_ratio(self):
        # 10x amplitude = +20 dB
        assert abs(_amplitude_to_db(10.0) - 20.0) < 0.01

    def test_half_amplitude(self):
        # 0.5x amplitude = -6.02 dB
        assert abs(_amplitude_to_db(0.5) - (-6.02)) < 0.1


class TestReadWavSamples:
    def test_reads_16bit_wav(self, tmp_path):
        wav_path = _create_test_wav(tmp_path / "test.wav", sample_rate=44100, duration_s=0.5)
        samples, sr, sw, nc = _read_wav_samples(wav_path)
        assert sr == 44100
        assert sw == 2
        assert nc == 1
        assert len(samples) == int(44100 * 0.5)

    def test_reads_correct_sample_rate(self, tmp_path):
        wav_path = _create_test_wav(tmp_path / "test.wav", sample_rate=22050)
        _, sr, _, _ = _read_wav_samples(wav_path)
        assert sr == 22050


class TestCheckVoiceActivity:
    def test_silent_signal_no_activity(self):
        samples = np.zeros(44100, dtype=np.float64)
        assert _check_voice_activity(samples, 44100) is False

    def test_empty_signal_no_activity(self):
        samples = np.array([], dtype=np.float64)
        assert _check_voice_activity(samples, 44100) is False

    def test_loud_signal_has_activity(self):
        # Amplitude well above the -60 dB threshold
        samples = np.full(44100, 5000.0, dtype=np.float64)
        assert _check_voice_activity(samples, 44100) is True

    def test_very_quiet_signal_no_activity(self):
        # Amplitude below -60 dB threshold (~32.7 for 16-bit)
        samples = np.full(44100, 10.0, dtype=np.float64)
        assert _check_voice_activity(samples, 44100) is False


class TestCheckSeparationQuality:
    def test_good_ratio_no_warnings(self):
        sample_rate = 44100
        n_samples = sample_rate  # 1 second
        # Voice at high amplitude, background at low amplitude
        voice = np.full(n_samples, 10000.0, dtype=np.float64)
        background = np.full(n_samples, 1000.0, dtype=np.float64)
        warnings = _check_separation_quality(voice, background, sample_rate, window_ms=500)
        assert len(warnings) == 0

    def test_poor_ratio_produces_warnings(self):
        sample_rate = 44100
        n_samples = sample_rate  # 1 second
        # Voice and background at similar levels (ratio < 3 dB)
        voice = np.full(n_samples, 1000.0, dtype=np.float64)
        background = np.full(n_samples, 900.0, dtype=np.float64)
        warnings = _check_separation_quality(voice, background, sample_rate, window_ms=500)
        assert len(warnings) > 0
        assert "Poor voice-to-background ratio" in warnings[0]

    def test_empty_samples_no_warnings(self):
        warnings = _check_separation_quality(
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            44100,
        )
        assert len(warnings) == 0

    def test_zero_background_no_warnings(self):
        sample_rate = 44100
        n_samples = sample_rate
        voice = np.full(n_samples, 1000.0, dtype=np.float64)
        background = np.zeros(n_samples, dtype=np.float64)
        warnings = _check_separation_quality(voice, background, sample_rate, window_ms=500)
        # Zero background means bg_rms=0 → skip (no warning)
        assert len(warnings) == 0

    def test_warning_includes_time_range(self):
        sample_rate = 44100
        n_samples = int(sample_rate * 0.5)  # 500ms
        voice = np.full(n_samples, 1000.0, dtype=np.float64)
        background = np.full(n_samples, 950.0, dtype=np.float64)
        warnings = _check_separation_quality(voice, background, sample_rate, window_ms=500)
        if warnings:
            assert "0ms" in warnings[0]


class TestCreateSilentWav:
    def test_creates_valid_wav(self, tmp_path):
        output = tmp_path / "silent.wav"
        _create_silent_wav(output, sample_rate=44100, n_samples=44100)
        assert output.exists()
        assert output.stat().st_size > 0

        # Verify it's a valid WAV
        with wave.open(str(output), "rb") as wf:
            assert wf.getframerate() == 44100
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getnframes() == 44100


class TestDemucsAudioSeparatorInit:
    def test_uses_config_model(self, default_config):
        sep = DemucsAudioSeparator(default_config)
        assert sep.model == "htdemucs"

    def test_uses_config_device(self, default_config):
        sep = DemucsAudioSeparator(default_config)
        assert sep.device == "cpu"

    def test_custom_config(self):
        config = SeparatorConfig(name="demucs", model="htdemucs_ft", device="cuda")
        sep = DemucsAudioSeparator(config)
        assert sep.model == "htdemucs_ft"
        assert sep.device == "cuda"


class TestDemucsEstimateCost:
    def test_always_returns_zero(self, separator):
        assert separator.estimate_cost(60.0) == 0.0
        assert separator.estimate_cost(3600.0) == 0.0
        assert separator.estimate_cost(0.0) == 0.0


class TestDemucsAudioSeparatorSeparate:
    @pytest.mark.asyncio
    async def test_successful_separation(self, separator, tmp_path):
        """Test successful Demucs separation with mocked subprocess."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        # Create input audio file
        audio_path = _create_test_wav(
            input_dir / "test_audio.wav", sample_rate=44100, duration_s=1.0, amplitude=10000
        )

        # Create the directory structure Demucs would output
        demucs_output = output_dir / "htdemucs" / "test_audio"
        demucs_output.mkdir(parents=True)
        _create_test_wav(demucs_output / "vocals.wav", sample_rate=44100, amplitude=10000)
        _create_test_wav(demucs_output / "no_vocals.wav", sample_rate=44100, amplitude=500)

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            result = await separator.separate(audio_path, output_dir)

        assert isinstance(result, SeparationResult)
        assert result.voice_path == output_dir / "voice.wav"
        assert result.background_path == output_dir / "background.wav"
        assert result.voice_path.exists()
        assert result.background_path.exists()

    @pytest.mark.asyncio
    async def test_subprocess_called_with_correct_args(self, separator, tmp_path):
        """Test that subprocess.run is called with the correct Demucs command."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        audio_path = _create_test_wav(input_dir / "myfile.wav")

        # Create Demucs output structure
        demucs_output = output_dir / "htdemucs" / "myfile"
        demucs_output.mkdir(parents=True)
        _create_test_wav(demucs_output / "vocals.wav", amplitude=10000)
        _create_test_wav(demucs_output / "no_vocals.wav", amplitude=500)

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            await separator.separate(audio_path, output_dir)

        mock_run.assert_called_once()
        call_args = mock_run.call_args
        cmd = call_args[0][0]
        assert cmd[0] == "python"
        assert cmd[1] == "-m"
        assert cmd[2] == "demucs"
        assert "--two-stems" in cmd
        assert "vocals" in cmd
        assert "-d" in cmd
        assert "cpu" in cmd
        assert "-n" in cmd
        assert "htdemucs" in cmd
        assert "-o" in cmd
        assert str(output_dir) in cmd
        assert str(audio_path) in cmd

    @pytest.mark.asyncio
    async def test_subprocess_failure_raises_runtime_error(self, separator, tmp_path):
        """Test that CalledProcessError from subprocess raises RuntimeError."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        audio_path = _create_test_wav(input_dir / "test.wav")

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                returncode=1,
                cmd=["python", "-m", "demucs"],
                stderr="CUDA out of memory",
            )
            with pytest.raises(RuntimeError, match="Demucs separation failed"):
                await separator.separate(audio_path, output_dir)

    @pytest.mark.asyncio
    async def test_missing_vocals_output_raises_error(self, separator, tmp_path):
        """Test error when Demucs doesn't produce vocals.wav."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        audio_path = _create_test_wav(input_dir / "test.wav")

        # Don't create expected output files
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            with pytest.raises(RuntimeError, match="did not produce vocals output"):
                await separator.separate(audio_path, output_dir)

    @pytest.mark.asyncio
    async def test_missing_no_vocals_output_raises_error(self, separator, tmp_path):
        """Test error when Demucs doesn't produce no_vocals.wav."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        audio_path = _create_test_wav(input_dir / "test.wav")

        # Create only vocals output
        demucs_output = output_dir / "htdemucs" / "test"
        demucs_output.mkdir(parents=True)
        _create_test_wav(demucs_output / "vocals.wav")
        # no_vocals.wav is missing

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            with pytest.raises(RuntimeError, match="did not produce no_vocals output"):
                await separator.separate(audio_path, output_dir)

    @pytest.mark.asyncio
    async def test_no_voice_activity_uses_original_as_background(self, separator, tmp_path):
        """Test that when no voice activity is detected, original audio is used as background."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        # Create input audio with content
        audio_path = _create_test_wav(
            input_dir / "test.wav", sample_rate=44100, duration_s=1.0, amplitude=5000
        )

        # Create Demucs output with silent vocals
        demucs_output = output_dir / "htdemucs" / "test"
        demucs_output.mkdir(parents=True)
        _create_silent_test_wav(demucs_output / "vocals.wav")
        _create_test_wav(demucs_output / "no_vocals.wav", amplitude=5000)

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            result = await separator.separate(audio_path, output_dir)

        assert any("No voice activity" in w for w in result.warnings)
        # Background should be a copy of original
        assert result.background_path.exists()
        assert result.background_path.stat().st_size > 0

    @pytest.mark.asyncio
    async def test_poor_separation_quality_produces_warnings(self, separator, tmp_path):
        """Test that poor voice-to-background ratio produces warnings."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        audio_path = _create_test_wav(input_dir / "test.wav", sample_rate=44100, duration_s=1.0)

        # Create output where voice and background are similar amplitude (poor ratio)
        demucs_output = output_dir / "htdemucs" / "test"
        demucs_output.mkdir(parents=True)
        _create_test_wav(demucs_output / "vocals.wav", sample_rate=44100, amplitude=1000)
        _create_test_wav(demucs_output / "no_vocals.wav", sample_rate=44100, amplitude=900)

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            result = await separator.separate(audio_path, output_dir)

        # Should have warnings about poor ratio
        assert any("Poor voice-to-background ratio" in w for w in result.warnings)

    @pytest.mark.asyncio
    async def test_output_dir_created_if_not_exists(self, separator, tmp_path):
        """Test that output directory is created if it doesn't exist."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "new_output" / "nested"

        audio_path = _create_test_wav(input_dir / "test.wav")

        # Create Demucs output in the expected location
        demucs_output = output_dir / "htdemucs" / "test"
        demucs_output.mkdir(parents=True)
        _create_test_wav(demucs_output / "vocals.wav", amplitude=10000)
        _create_test_wav(demucs_output / "no_vocals.wav", amplitude=500)

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            result = await separator.separate(audio_path, output_dir)

        assert output_dir.exists()
        assert result.voice_path.exists()

    @pytest.mark.asyncio
    async def test_custom_model_in_output_path(self, tmp_path):
        """Test that custom model name is used in output path resolution."""
        config = SeparatorConfig(name="demucs", model="htdemucs_ft", device="cpu")
        sep = DemucsAudioSeparator(config)

        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        audio_path = _create_test_wav(input_dir / "audio.wav")

        # Create output using custom model name
        demucs_output = output_dir / "htdemucs_ft" / "audio"
        demucs_output.mkdir(parents=True)
        _create_test_wav(demucs_output / "vocals.wav", amplitude=10000)
        _create_test_wav(demucs_output / "no_vocals.wav", amplitude=500)

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            result = await sep.separate(audio_path, output_dir)

        assert result.voice_path.exists()
        assert result.background_path.exists()

    @pytest.mark.asyncio
    async def test_error_message_includes_stderr(self, separator, tmp_path):
        """Test that RuntimeError message includes subprocess stderr."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        audio_path = _create_test_wav(input_dir / "test.wav")

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                returncode=2,
                cmd=["python", "-m", "demucs"],
                stderr="Model file not found",
            )
            with pytest.raises(RuntimeError, match="Model file not found"):
                await separator.separate(audio_path, output_dir)

    @pytest.mark.asyncio
    async def test_cleanup_removes_demucs_intermediate_dir(self, separator, tmp_path):
        """Test that Demucs intermediate directory is cleaned up after separation."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        audio_path = _create_test_wav(input_dir / "test.wav", amplitude=10000)

        demucs_output = output_dir / "htdemucs" / "test"
        demucs_output.mkdir(parents=True)
        _create_test_wav(demucs_output / "vocals.wav", amplitude=10000)
        _create_test_wav(demucs_output / "no_vocals.wav", amplitude=500)

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            await separator.separate(audio_path, output_dir)

        # The htdemucs directory should be cleaned up
        assert not (output_dir / "htdemucs").exists()

"""Unit tests for the FFmpeg audio extractor engine."""

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from dubbing.engines.extractor import (
    ExtractionError,
    MAX_DURATION_DIFF_MS,
    _get_audio_stream_info,
    _get_duration_seconds,
    extract_audio,
)
from dubbing.utils.validation import ValidationError


class TestGetAudioStreamInfo:
    def test_returns_first_audio_stream(self, tmp_path):
        """Should return metadata from the first audio stream."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        ffprobe_output = json.dumps({
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "48000",
                    "channels": 2,
                }
            ]
        })

        with patch("dubbing.engines.extractor.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=ffprobe_output,
                stderr="",
            )
            info = _get_audio_stream_info(video)

        assert info["sample_rate"] == "48000"
        assert info["channels"] == 2
        assert info["codec_name"] == "aac"

    def test_ffprobe_not_found(self, tmp_path):
        """Should raise ExtractionError when ffprobe is not installed."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch(
            "dubbing.engines.extractor.subprocess.run",
            side_effect=FileNotFoundError,
        ):
            with pytest.raises(ExtractionError, match="ffprobe not found"):
                _get_audio_stream_info(video)

    def test_ffprobe_timeout(self, tmp_path):
        """Should raise ExtractionError on ffprobe timeout."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch(
            "dubbing.engines.extractor.subprocess.run",
            side_effect=subprocess.TimeoutExpired("ffprobe", 30),
        ):
            with pytest.raises(ExtractionError, match="Timeout"):
                _get_audio_stream_info(video)

    def test_ffprobe_nonzero_exit(self, tmp_path):
        """Should raise ExtractionError when ffprobe returns non-zero."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch("dubbing.engines.extractor.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1,
                stdout="",
                stderr="Invalid data",
            )
            with pytest.raises(ExtractionError, match="ffprobe failed"):
                _get_audio_stream_info(video)

    def test_ffprobe_invalid_json(self, tmp_path):
        """Should raise ExtractionError on unparseable ffprobe output."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch("dubbing.engines.extractor.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="not valid json",
                stderr="",
            )
            with pytest.raises(ExtractionError, match="Failed to parse"):
                _get_audio_stream_info(video)

    def test_no_audio_streams(self, tmp_path):
        """Should raise ExtractionError when no audio streams found."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        ffprobe_output = json.dumps({"streams": []})

        with patch("dubbing.engines.extractor.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=ffprobe_output,
                stderr="",
            )
            with pytest.raises(ExtractionError, match="No audio stream found"):
                _get_audio_stream_info(video)


class TestGetDurationSeconds:
    def test_returns_duration(self, tmp_path):
        """Should return duration as float from ffprobe format info."""
        audio = tmp_path / "audio.wav"
        audio.write_bytes(b"\x00" * 100)

        ffprobe_output = json.dumps({
            "format": {"duration": "125.432"}
        })

        with patch("dubbing.engines.extractor.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=ffprobe_output,
                stderr="",
            )
            duration = _get_duration_seconds(audio)

        assert duration == pytest.approx(125.432)

    def test_ffprobe_not_found(self, tmp_path):
        """Should raise ExtractionError when ffprobe missing."""
        audio = tmp_path / "audio.wav"
        audio.write_bytes(b"\x00" * 100)

        with patch(
            "dubbing.engines.extractor.subprocess.run",
            side_effect=FileNotFoundError,
        ):
            with pytest.raises(ExtractionError, match="ffprobe not found"):
                _get_duration_seconds(audio)

    def test_ffprobe_timeout(self, tmp_path):
        """Should raise ExtractionError on timeout."""
        audio = tmp_path / "audio.wav"
        audio.write_bytes(b"\x00" * 100)

        with patch(
            "dubbing.engines.extractor.subprocess.run",
            side_effect=subprocess.TimeoutExpired("ffprobe", 30),
        ):
            with pytest.raises(ExtractionError, match="Timeout"):
                _get_duration_seconds(audio)

    def test_ffprobe_nonzero_exit(self, tmp_path):
        """Should raise ExtractionError on non-zero exit code."""
        audio = tmp_path / "audio.wav"
        audio.write_bytes(b"\x00" * 100)

        with patch("dubbing.engines.extractor.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1,
                stdout="",
                stderr="error",
            )
            with pytest.raises(ExtractionError, match="ffprobe failed"):
                _get_duration_seconds(audio)

    def test_no_duration_field(self, tmp_path):
        """Should raise ExtractionError when duration is missing from output."""
        audio = tmp_path / "audio.wav"
        audio.write_bytes(b"\x00" * 100)

        ffprobe_output = json.dumps({"format": {}})

        with patch("dubbing.engines.extractor.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=ffprobe_output,
                stderr="",
            )
            with pytest.raises(ExtractionError, match="Could not determine duration"):
                _get_duration_seconds(audio)

    def test_invalid_duration_value(self, tmp_path):
        """Should raise ExtractionError on non-numeric duration."""
        audio = tmp_path / "audio.wav"
        audio.write_bytes(b"\x00" * 100)

        ffprobe_output = json.dumps({"format": {"duration": "N/A"}})

        with patch("dubbing.engines.extractor.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=ffprobe_output,
                stderr="",
            )
            with pytest.raises(ExtractionError, match="Invalid duration value"):
                _get_duration_seconds(audio)


class TestExtractAudio:
    """Tests for the main extract_audio async function."""

    @pytest.fixture
    def valid_video(self, tmp_path):
        """Create a valid video file for testing."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 1024)
        return video

    @pytest.fixture
    def output_wav(self, tmp_path):
        """Output path for extracted audio."""
        return tmp_path / "output" / "audio.wav"

    @pytest.fixture
    def mock_stream_info(self):
        """Standard ffprobe stream info response."""
        return json.dumps({
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "44100",
                    "channels": 2,
                }
            ]
        })

    @pytest.fixture
    def mock_duration_source(self):
        """Duration response for source file."""
        return json.dumps({"format": {"duration": "60.500"}})

    @pytest.fixture
    def mock_duration_output(self):
        """Duration response for output file (within tolerance)."""
        return json.dumps({"format": {"duration": "60.520"}})

    @pytest.mark.asyncio
    async def test_successful_extraction(
        self, valid_video, output_wav, mock_stream_info, mock_duration_source, mock_duration_output
    ):
        """Full successful extraction flow."""
        # We need to mock both validate_has_audio_track and the subprocess calls
        with patch("dubbing.engines.extractor.validate_input_file") as mock_validate_input, \
             patch("dubbing.engines.extractor.validate_has_audio_track") as mock_validate_audio, \
             patch("dubbing.engines.extractor.subprocess.run") as mock_run:

            # Setup subprocess responses in order:
            # 1. _get_audio_stream_info (ffprobe -show_streams)
            # 2. ffmpeg extraction
            # 3. _get_duration_seconds for source (ffprobe -show_format)
            # 4. _get_duration_seconds for output (ffprobe -show_format)
            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=mock_stream_info, stderr=""),
                MagicMock(returncode=0, stdout="", stderr=""),  # ffmpeg
                MagicMock(returncode=0, stdout=mock_duration_source, stderr=""),
                MagicMock(returncode=0, stdout=mock_duration_output, stderr=""),
            ]

            # Create the output file to simulate ffmpeg creating it
            output_wav.parent.mkdir(parents=True, exist_ok=True)
            output_wav.write_bytes(b"\x00" * 500)

            result = await extract_audio(valid_video, output_wav)

            assert result == output_wav
            mock_validate_input.assert_called_once_with(valid_video)
            mock_validate_audio.assert_called_once_with(valid_video)

    @pytest.mark.asyncio
    async def test_validation_error_propagates(self, tmp_path):
        """ValidationError from validate_input_file propagates."""
        missing_file = tmp_path / "nonexistent.mp4"
        output = tmp_path / "output.wav"

        with pytest.raises(ValidationError, match="not found"):
            await extract_audio(missing_file, output)

    @pytest.mark.asyncio
    async def test_unsupported_format_error(self, tmp_path):
        """Unsupported format raises ValidationError."""
        video = tmp_path / "video.flv"
        video.write_bytes(b"\x00" * 100)
        output = tmp_path / "output.wav"

        with pytest.raises(ValidationError, match="Unsupported"):
            await extract_audio(video, output)

    @pytest.mark.asyncio
    async def test_no_audio_track_error(self, valid_video, output_wav):
        """Files without audio track raise ValidationError."""
        with patch("dubbing.engines.extractor.validate_input_file"), \
             patch(
                 "dubbing.engines.extractor.validate_has_audio_track",
                 side_effect=ValidationError("does not contain an audio track"),
             ):
            with pytest.raises(ValidationError, match="audio track"):
                await extract_audio(valid_video, output_wav)

    @pytest.mark.asyncio
    async def test_ffmpeg_not_found(self, valid_video, output_wav, mock_stream_info):
        """Raises ExtractionError when ffmpeg binary is not found."""
        with patch("dubbing.engines.extractor.validate_input_file"), \
             patch("dubbing.engines.extractor.validate_has_audio_track"), \
             patch("dubbing.engines.extractor.subprocess.run") as mock_run:

            # First call: _get_audio_stream_info succeeds
            # Second call: ffmpeg not found
            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=mock_stream_info, stderr=""),
                FileNotFoundError(),
            ]

            with pytest.raises(ExtractionError, match="ffmpeg not found"):
                await extract_audio(valid_video, output_wav)

    @pytest.mark.asyncio
    async def test_ffmpeg_timeout(self, valid_video, output_wav, mock_stream_info):
        """Raises ExtractionError when ffmpeg times out."""
        with patch("dubbing.engines.extractor.validate_input_file"), \
             patch("dubbing.engines.extractor.validate_has_audio_track"), \
             patch("dubbing.engines.extractor.subprocess.run") as mock_run:

            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=mock_stream_info, stderr=""),
                subprocess.TimeoutExpired("ffmpeg", 600),
            ]

            with pytest.raises(ExtractionError, match="timed out"):
                await extract_audio(valid_video, output_wav)

    @pytest.mark.asyncio
    async def test_ffmpeg_nonzero_exit(self, valid_video, output_wav, mock_stream_info):
        """Raises ExtractionError when ffmpeg returns non-zero exit code."""
        with patch("dubbing.engines.extractor.validate_input_file"), \
             patch("dubbing.engines.extractor.validate_has_audio_track"), \
             patch("dubbing.engines.extractor.subprocess.run") as mock_run:

            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=mock_stream_info, stderr=""),
                MagicMock(returncode=1, stdout="", stderr="Conversion failed"),
            ]

            with pytest.raises(ExtractionError, match="extraction failed"):
                await extract_audio(valid_video, output_wav)

    @pytest.mark.asyncio
    async def test_output_file_not_created(self, valid_video, output_wav, mock_stream_info):
        """Raises ExtractionError if output file doesn't exist after ffmpeg."""
        with patch("dubbing.engines.extractor.validate_input_file"), \
             patch("dubbing.engines.extractor.validate_has_audio_track"), \
             patch("dubbing.engines.extractor.subprocess.run") as mock_run:

            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=mock_stream_info, stderr=""),
                MagicMock(returncode=0, stdout="", stderr=""),  # ffmpeg "success"
            ]

            # Don't create the output file — simulate ffmpeg silently failing
            output_wav.parent.mkdir(parents=True, exist_ok=True)

            with pytest.raises(ExtractionError, match="output file not found"):
                await extract_audio(valid_video, output_wav)

    @pytest.mark.asyncio
    async def test_output_file_empty(self, valid_video, output_wav, mock_stream_info):
        """Raises ExtractionError if output file is empty."""
        with patch("dubbing.engines.extractor.validate_input_file"), \
             patch("dubbing.engines.extractor.validate_has_audio_track"), \
             patch("dubbing.engines.extractor.subprocess.run") as mock_run:

            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=mock_stream_info, stderr=""),
                MagicMock(returncode=0, stdout="", stderr=""),
            ]

            output_wav.parent.mkdir(parents=True, exist_ok=True)
            output_wav.write_bytes(b"")  # Empty file

            with pytest.raises(ExtractionError, match="empty output file"):
                await extract_audio(valid_video, output_wav)

    @pytest.mark.asyncio
    async def test_duration_diff_exceeds_tolerance(
        self, valid_video, output_wav, mock_stream_info
    ):
        """Raises ExtractionError when output duration differs by > 100ms."""
        with patch("dubbing.engines.extractor.validate_input_file"), \
             patch("dubbing.engines.extractor.validate_has_audio_track"), \
             patch("dubbing.engines.extractor.subprocess.run") as mock_run:

            # Duration diff: 60.5 - 60.0 = 0.5s = 500ms > 100ms
            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=mock_stream_info, stderr=""),
                MagicMock(returncode=0, stdout="", stderr=""),  # ffmpeg
                MagicMock(
                    returncode=0,
                    stdout=json.dumps({"format": {"duration": "60.500"}}),
                    stderr="",
                ),
                MagicMock(
                    returncode=0,
                    stdout=json.dumps({"format": {"duration": "60.000"}}),
                    stderr="",
                ),
            ]

            output_wav.parent.mkdir(parents=True, exist_ok=True)
            output_wav.write_bytes(b"\x00" * 500)

            with pytest.raises(ExtractionError, match="duration differs"):
                await extract_audio(valid_video, output_wav)

    @pytest.mark.asyncio
    async def test_duration_within_tolerance(
        self, valid_video, output_wav, mock_stream_info
    ):
        """Duration diff under 100ms should pass."""
        with patch("dubbing.engines.extractor.validate_input_file"), \
             patch("dubbing.engines.extractor.validate_has_audio_track"), \
             patch("dubbing.engines.extractor.subprocess.run") as mock_run:

            # Duration diff: 60.500 - 60.450 = 0.05s = 50ms < 100ms
            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=mock_stream_info, stderr=""),
                MagicMock(returncode=0, stdout="", stderr=""),  # ffmpeg
                MagicMock(
                    returncode=0,
                    stdout=json.dumps({"format": {"duration": "60.500"}}),
                    stderr="",
                ),
                MagicMock(
                    returncode=0,
                    stdout=json.dumps({"format": {"duration": "60.450"}}),
                    stderr="",
                ),
            ]

            output_wav.parent.mkdir(parents=True, exist_ok=True)
            output_wav.write_bytes(b"\x00" * 500)

            result = await extract_audio(valid_video, output_wav)
            assert result == output_wav

    @pytest.mark.asyncio
    async def test_extracts_first_audio_track(self, valid_video, output_wav, mock_stream_info):
        """FFmpeg command uses -map 0:a:0 to select first audio track."""
        with patch("dubbing.engines.extractor.validate_input_file"), \
             patch("dubbing.engines.extractor.validate_has_audio_track"), \
             patch("dubbing.engines.extractor.subprocess.run") as mock_run:

            mock_duration = json.dumps({"format": {"duration": "10.000"}})
            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=mock_stream_info, stderr=""),
                MagicMock(returncode=0, stdout="", stderr=""),  # ffmpeg
                MagicMock(returncode=0, stdout=mock_duration, stderr=""),
                MagicMock(returncode=0, stdout=mock_duration, stderr=""),
            ]

            output_wav.parent.mkdir(parents=True, exist_ok=True)
            output_wav.write_bytes(b"\x00" * 500)

            await extract_audio(valid_video, output_wav)

            # Check the ffmpeg call (second call)
            ffmpeg_call = mock_run.call_args_list[1]
            ffmpeg_cmd = ffmpeg_call[0][0]  # First positional arg
            assert "-map" in ffmpeg_cmd
            map_idx = ffmpeg_cmd.index("-map")
            assert ffmpeg_cmd[map_idx + 1] == "0:a:0"

    @pytest.mark.asyncio
    async def test_preserves_sample_rate_and_channels(self, valid_video, output_wav):
        """FFmpeg command preserves the original sample rate and channel count."""
        stream_info_48k_mono = json.dumps({
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "flac",
                    "sample_rate": "96000",
                    "channels": 1,
                }
            ]
        })

        with patch("dubbing.engines.extractor.validate_input_file"), \
             patch("dubbing.engines.extractor.validate_has_audio_track"), \
             patch("dubbing.engines.extractor.subprocess.run") as mock_run:

            mock_duration = json.dumps({"format": {"duration": "5.000"}})
            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=stream_info_48k_mono, stderr=""),
                MagicMock(returncode=0, stdout="", stderr=""),  # ffmpeg
                MagicMock(returncode=0, stdout=mock_duration, stderr=""),
                MagicMock(returncode=0, stdout=mock_duration, stderr=""),
            ]

            output_wav.parent.mkdir(parents=True, exist_ok=True)
            output_wav.write_bytes(b"\x00" * 500)

            await extract_audio(valid_video, output_wav)

            # Check ffmpeg command uses original sample rate and channels
            ffmpeg_call = mock_run.call_args_list[1]
            ffmpeg_cmd = ffmpeg_call[0][0]

            ar_idx = ffmpeg_cmd.index("-ar")
            assert ffmpeg_cmd[ar_idx + 1] == "96000"

            ac_idx = ffmpeg_cmd.index("-ac")
            assert ffmpeg_cmd[ac_idx + 1] == "1"

    @pytest.mark.asyncio
    async def test_creates_output_directory(self, valid_video, tmp_path, mock_stream_info):
        """Should create intermediate directories for output path."""
        output = tmp_path / "deep" / "nested" / "dir" / "audio.wav"

        with patch("dubbing.engines.extractor.validate_input_file"), \
             patch("dubbing.engines.extractor.validate_has_audio_track"), \
             patch("dubbing.engines.extractor.subprocess.run") as mock_run:

            mock_duration = json.dumps({"format": {"duration": "10.000"}})
            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=mock_stream_info, stderr=""),
                MagicMock(returncode=0, stdout="", stderr=""),
                MagicMock(returncode=0, stdout=mock_duration, stderr=""),
                MagicMock(returncode=0, stdout=mock_duration, stderr=""),
            ]

            # Simulate ffmpeg creating the file after directory creation
            def create_file_side_effect(*args, **kwargs):
                # This is called in order, so by the 2nd call (ffmpeg), dir should exist
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(b"\x00" * 500)
                return MagicMock(returncode=0, stdout="", stderr="")

            # Override second call to also create the file
            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=mock_stream_info, stderr=""),
                create_file_side_effect(),
                MagicMock(returncode=0, stdout=mock_duration, stderr=""),
                MagicMock(returncode=0, stdout=mock_duration, stderr=""),
            ]

            result = await extract_audio(valid_video, output)
            assert result == output
            assert output.parent.exists()

    @pytest.mark.asyncio
    async def test_uses_pcm_s16le_codec(self, valid_video, output_wav, mock_stream_info):
        """FFmpeg should use pcm_s16le codec for lossless WAV output."""
        with patch("dubbing.engines.extractor.validate_input_file"), \
             patch("dubbing.engines.extractor.validate_has_audio_track"), \
             patch("dubbing.engines.extractor.subprocess.run") as mock_run:

            mock_duration = json.dumps({"format": {"duration": "10.000"}})
            mock_run.side_effect = [
                MagicMock(returncode=0, stdout=mock_stream_info, stderr=""),
                MagicMock(returncode=0, stdout="", stderr=""),
                MagicMock(returncode=0, stdout=mock_duration, stderr=""),
                MagicMock(returncode=0, stdout=mock_duration, stderr=""),
            ]

            output_wav.parent.mkdir(parents=True, exist_ok=True)
            output_wav.write_bytes(b"\x00" * 500)

            await extract_audio(valid_video, output_wav)

            ffmpeg_call = mock_run.call_args_list[1]
            ffmpeg_cmd = ffmpeg_call[0][0]

            assert "-acodec" in ffmpeg_cmd
            acodec_idx = ffmpeg_cmd.index("-acodec")
            assert ffmpeg_cmd[acodec_idx + 1] == "pcm_s16le"

    @pytest.mark.asyncio
    async def test_file_exceeds_size_limit(self, tmp_path):
        """File exceeding 10 GB raises ValidationError from validation module."""
        huge_video = tmp_path / "huge.mp4"
        huge_video.write_bytes(b"\x00" * 100)  # Small file but we test via validation
        output = tmp_path / "out.wav"

        # validate_input_file will raise for size > 10 GB
        with patch(
            "dubbing.engines.extractor.validate_input_file",
            side_effect=ValidationError("exceeds the 10 GB size limit"),
        ):
            with pytest.raises(ValidationError, match="size limit"):
                await extract_audio(huge_video, output)

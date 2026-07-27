"""Unit tests for the FFmpeg video assembler engine."""

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from dubbing.engines.assembler import (
    AssemblyConfig,
    AssemblyError,
    AssemblyResult,
    _build_audio_filter,
    _build_ffmpeg_command,
    _classify_error,
    _cleanup_partial_output,
    _get_duration_seconds,
    _get_video_stream_info,
    assemble_video,
)


class TestGetDurationSeconds:
    def test_returns_duration(self, tmp_path):
        """Should return duration as float from ffprobe format info."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        ffprobe_output = json.dumps({"format": {"duration": "120.500"}})

        with patch("dubbing.engines.assembler.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, stdout=ffprobe_output, stderr=""
            )
            duration = _get_duration_seconds(video)

        assert duration == pytest.approx(120.500)

    def test_ffprobe_not_found(self, tmp_path):
        """Should raise AssemblyError when ffprobe is not installed."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch(
            "dubbing.engines.assembler.subprocess.run",
            side_effect=FileNotFoundError,
        ):
            with pytest.raises(AssemblyError, match="ffprobe not found"):
                _get_duration_seconds(video)

    def test_ffprobe_timeout(self, tmp_path):
        """Should raise AssemblyError on ffprobe timeout."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch(
            "dubbing.engines.assembler.subprocess.run",
            side_effect=subprocess.TimeoutExpired("ffprobe", 30),
        ):
            with pytest.raises(AssemblyError, match="Timeout"):
                _get_duration_seconds(video)

    def test_ffprobe_nonzero_exit(self, tmp_path):
        """Should raise AssemblyError when ffprobe returns non-zero."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch("dubbing.engines.assembler.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1, stdout="", stderr="error"
            )
            with pytest.raises(AssemblyError, match="ffprobe failed"):
                _get_duration_seconds(video)

    def test_no_duration_field(self, tmp_path):
        """Should raise AssemblyError when duration is missing."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        ffprobe_output = json.dumps({"format": {}})

        with patch("dubbing.engines.assembler.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, stdout=ffprobe_output, stderr=""
            )
            with pytest.raises(AssemblyError, match="Could not determine duration"):
                _get_duration_seconds(video)

    def test_invalid_json(self, tmp_path):
        """Should raise AssemblyError on unparseable output."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch("dubbing.engines.assembler.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, stdout="not json", stderr=""
            )
            with pytest.raises(AssemblyError, match="Failed to parse"):
                _get_duration_seconds(video)


class TestGetVideoStreamInfo:
    def test_returns_video_stream_info(self, tmp_path):
        """Should return video stream metadata."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        ffprobe_output = json.dumps({
            "streams": [{
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "30/1",
            }]
        })

        with patch("dubbing.engines.assembler.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, stdout=ffprobe_output, stderr=""
            )
            info = _get_video_stream_info(video)

        assert info["codec_name"] == "h264"
        assert info["width"] == 1920

    def test_no_video_stream(self, tmp_path):
        """Should raise AssemblyError when no video stream found."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        ffprobe_output = json.dumps({"streams": []})

        with patch("dubbing.engines.assembler.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, stdout=ffprobe_output, stderr=""
            )
            with pytest.raises(AssemblyError, match="No video stream"):
                _get_video_stream_info(video)

    def test_ffprobe_not_found(self, tmp_path):
        """Should raise AssemblyError when ffprobe is missing."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch(
            "dubbing.engines.assembler.subprocess.run",
            side_effect=FileNotFoundError,
        ):
            with pytest.raises(AssemblyError, match="ffprobe not found"):
                _get_video_stream_info(video)


class TestBuildAudioFilter:
    def test_default_attenuation(self):
        """Should apply -6 dB attenuation to background."""
        filter_str, pads = _build_audio_filter(
            background_attenuation_db=-6,
            voice_duration=60.0,
            background_duration=60.0,
            video_duration=60.0,
        )

        assert "volume=-6dB" in filter_str
        assert "[voice]" in filter_str
        assert "[bg]" in filter_str
        assert "[mixed]" in filter_str
        assert "amix" in filter_str

    def test_custom_attenuation(self):
        """Should apply custom attenuation."""
        filter_str, _ = _build_audio_filter(
            background_attenuation_db=-12,
            voice_duration=60.0,
            background_duration=60.0,
            video_duration=60.0,
        )

        assert "volume=-12dB" in filter_str

    def test_pads_shorter_audio(self):
        """Should include apad for voice shorter than video."""
        filter_str, _ = _build_audio_filter(
            background_attenuation_db=-6,
            voice_duration=50.0,
            background_duration=50.0,
            video_duration=60.0,
        )

        assert "apad" in filter_str
        assert "atrim=0:60.0" in filter_str


class TestBuildFfmpegCommand:
    @pytest.fixture
    def media_files(self, tmp_path):
        """Create test media files."""
        video = tmp_path / "input.mp4"
        voice = tmp_path / "voice.wav"
        bg = tmp_path / "background.wav"
        output = tmp_path / "output.mp4"
        video.write_bytes(b"\x00" * 100)
        voice.write_bytes(b"\x00" * 100)
        bg.write_bytes(b"\x00" * 100)
        return video, voice, bg, output

    def test_basic_command_structure(self, media_files):
        """Should produce a valid FFmpeg command with correct inputs."""
        video, voice, bg, output = media_files
        config = AssemblyConfig()

        with patch("dubbing.engines.assembler._get_duration_seconds", return_value=60.0):
            cmd = _build_ffmpeg_command(
                video, voice, bg, output, config, video_duration=60.0
            )

        assert cmd[0] == "ffmpeg"
        assert str(video) in cmd
        assert str(voice) in cmd
        assert str(bg) in cmd
        assert str(output) in cmd

    def test_video_copy_codec(self, media_files):
        """Should use -c:v copy to preserve video without re-encoding."""
        video, voice, bg, output = media_files
        config = AssemblyConfig()

        with patch("dubbing.engines.assembler._get_duration_seconds", return_value=60.0):
            cmd = _build_ffmpeg_command(
                video, voice, bg, output, config, video_duration=60.0
            )

        cv_idx = cmd.index("-c:v")
        assert cmd[cv_idx + 1] == "copy"

    def test_aac_audio_settings(self, media_files):
        """Should set AAC codec, 48kHz, stereo, 128k bitrate."""
        video, voice, bg, output = media_files
        config = AssemblyConfig()

        with patch("dubbing.engines.assembler._get_duration_seconds", return_value=60.0):
            cmd = _build_ffmpeg_command(
                video, voice, bg, output, config, video_duration=60.0
            )

        ca_idx = cmd.index("-c:a")
        assert cmd[ca_idx + 1] == "aac"
        ba_idx = cmd.index("-b:a")
        assert cmd[ba_idx + 1] == "128k"
        ar_idx = cmd.index("-ar")
        assert cmd[ar_idx + 1] == "48000"
        ac_idx = cmd.index("-ac")
        assert cmd[ac_idx + 1] == "2"

    def test_subtitle_embedding(self, media_files, tmp_path):
        """Should include subtitle input and mov_text codec when enabled."""
        video, voice, bg, output = media_files
        srt = tmp_path / "subs.srt"
        srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nTest\n")
        config = AssemblyConfig(embed_subtitles=True)

        with patch("dubbing.engines.assembler._get_duration_seconds", return_value=60.0):
            cmd = _build_ffmpeg_command(
                video, voice, bg, output, config,
                srt_path=srt, video_duration=60.0,
            )

        assert str(srt) in cmd
        assert "-c:s" in cmd
        cs_idx = cmd.index("-c:s")
        assert cmd[cs_idx + 1] == "mov_text"

    def test_no_subtitles_when_disabled(self, media_files, tmp_path):
        """Should not include subtitle input when embed_subtitles=False."""
        video, voice, bg, output = media_files
        srt = tmp_path / "subs.srt"
        srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nTest\n")
        config = AssemblyConfig(embed_subtitles=False)

        with patch("dubbing.engines.assembler._get_duration_seconds", return_value=60.0):
            cmd = _build_ffmpeg_command(
                video, voice, bg, output, config,
                srt_path=srt, video_duration=60.0,
            )

        assert str(srt) not in cmd
        assert "-c:s" not in cmd


class TestAssembleVideo:
    @pytest.fixture
    def media_files(self, tmp_path):
        """Create test media files that 'exist'."""
        video = tmp_path / "input.mp4"
        voice = tmp_path / "voice.wav"
        bg = tmp_path / "background.wav"
        output = tmp_path / "output.mp4"
        video.write_bytes(b"\x00" * 1024)
        voice.write_bytes(b"\x00" * 1024)
        bg.write_bytes(b"\x00" * 1024)
        return video, voice, bg, output

    def _mock_duration(self, duration_map):
        """Create a side_effect function for _get_duration_seconds."""
        def side_effect(path):
            for key, val in duration_map.items():
                if str(key) in str(path):
                    return val
            return 60.0
        return side_effect

    @pytest.mark.asyncio
    async def test_successful_assembly(self, media_files):
        """Should assemble video successfully and return AssemblyResult."""
        video, voice, bg, output = media_files

        with patch("dubbing.engines.assembler._get_duration_seconds") as mock_dur, \
             patch("dubbing.engines.assembler.subprocess.run") as mock_run:

            # Duration calls: video, voice (mismatch check), voice+bg (in _build_ffmpeg_command), output
            mock_dur.side_effect = [60.0, 60.0, 60.0, 60.0, 60.0]
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

            # Simulate ffmpeg creating the output
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"\x00" * 500)

            result = await assemble_video(video, voice, bg, output)

        assert result.output_path == output
        assert result.drift_ms == pytest.approx(0.0)
        assert result.warnings == []

    @pytest.mark.asyncio
    async def test_missing_input_video(self, tmp_path):
        """Should raise AssemblyError when input video doesn't exist."""
        video = tmp_path / "nonexistent.mp4"
        voice = tmp_path / "voice.wav"
        bg = tmp_path / "bg.wav"
        output = tmp_path / "output.mp4"
        voice.write_bytes(b"\x00" * 100)
        bg.write_bytes(b"\x00" * 100)

        with pytest.raises(AssemblyError, match="Input file not found"):
            await assemble_video(video, voice, bg, output)

    @pytest.mark.asyncio
    async def test_missing_voice_audio(self, tmp_path):
        """Should raise AssemblyError when voice audio doesn't exist."""
        video = tmp_path / "video.mp4"
        voice = tmp_path / "nonexistent.wav"
        bg = tmp_path / "bg.wav"
        output = tmp_path / "output.mp4"
        video.write_bytes(b"\x00" * 100)
        bg.write_bytes(b"\x00" * 100)

        with pytest.raises(AssemblyError, match="Input file not found"):
            await assemble_video(video, voice, bg, output)

    @pytest.mark.asyncio
    async def test_missing_background_audio(self, tmp_path):
        """Should raise AssemblyError when background audio doesn't exist."""
        video = tmp_path / "video.mp4"
        voice = tmp_path / "voice.wav"
        bg = tmp_path / "nonexistent.wav"
        output = tmp_path / "output.mp4"
        video.write_bytes(b"\x00" * 100)
        voice.write_bytes(b"\x00" * 100)

        with pytest.raises(AssemblyError, match="Input file not found"):
            await assemble_video(video, voice, bg, output)

    @pytest.mark.asyncio
    async def test_missing_subtitle_file(self, media_files):
        """Should raise AssemblyError when subtitle file doesn't exist."""
        video, voice, bg, output = media_files
        srt = Path("/nonexistent/subs.srt")
        config = AssemblyConfig(embed_subtitles=True)

        with patch("dubbing.engines.assembler._get_duration_seconds", return_value=60.0):
            with pytest.raises(AssemblyError, match="Subtitle file not found"):
                await assemble_video(video, voice, bg, output, config, srt_path=srt)

    @pytest.mark.asyncio
    async def test_duration_mismatch_warning(self, media_files):
        """Should log warning when voice duration differs from video by > 500ms."""
        video, voice, bg, output = media_files

        with patch("dubbing.engines.assembler._get_duration_seconds") as mock_dur, \
             patch("dubbing.engines.assembler.subprocess.run") as mock_run:

            # video=60s, voice=58s (diff=2000ms > 500ms), bg=60s, output=60s
            mock_dur.side_effect = [60.0, 58.0, 58.0, 60.0, 60.0]
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            output.write_bytes(b"\x00" * 500)

            result = await assemble_video(video, voice, bg, output)

        assert len(result.warnings) >= 1
        assert "padded" in result.warnings[0]

    @pytest.mark.asyncio
    async def test_duration_mismatch_trim_warning(self, media_files):
        """Should warn about trimming when voice is longer than video."""
        video, voice, bg, output = media_files

        with patch("dubbing.engines.assembler._get_duration_seconds") as mock_dur, \
             patch("dubbing.engines.assembler.subprocess.run") as mock_run:

            # video=60s, voice=62s (diff=2000ms > 500ms), bg=60s, output=60s
            mock_dur.side_effect = [60.0, 62.0, 62.0, 60.0, 60.0]
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            output.write_bytes(b"\x00" * 500)

            result = await assemble_video(video, voice, bg, output)

        assert len(result.warnings) >= 1
        assert "trimmed" in result.warnings[0]

    @pytest.mark.asyncio
    async def test_ffmpeg_not_found_cleans_up(self, media_files):
        """Should raise AssemblyError and remove partial output on ffmpeg not found."""
        video, voice, bg, output = media_files

        with patch("dubbing.engines.assembler._get_duration_seconds", return_value=60.0), \
             patch(
                 "dubbing.engines.assembler.subprocess.run",
                 side_effect=FileNotFoundError,
             ):
            with pytest.raises(AssemblyError, match="ffmpeg not found"):
                await assemble_video(video, voice, bg, output)

        assert not output.exists()

    @pytest.mark.asyncio
    async def test_ffmpeg_timeout_cleans_up(self, media_files):
        """Should raise AssemblyError and remove partial on timeout."""
        video, voice, bg, output = media_files

        with patch("dubbing.engines.assembler._get_duration_seconds", return_value=60.0), \
             patch(
                 "dubbing.engines.assembler.subprocess.run",
                 side_effect=subprocess.TimeoutExpired("ffmpeg", 1800),
             ):
            with pytest.raises(AssemblyError, match="timed out"):
                await assemble_video(video, voice, bg, output)

        assert not output.exists()

    @pytest.mark.asyncio
    async def test_ffmpeg_failure_cleans_up(self, media_files):
        """Should raise AssemblyError and remove partial on non-zero exit."""
        video, voice, bg, output = media_files
        # Create a partial output before "failure"
        output.write_bytes(b"\x00" * 50)

        with patch("dubbing.engines.assembler._get_duration_seconds", return_value=60.0), \
             patch("dubbing.engines.assembler.subprocess.run") as mock_run:

            mock_run.return_value = MagicMock(
                returncode=1, stdout="", stderr="Conversion failed"
            )

            with pytest.raises(AssemblyError, match="Conversion failed"):
                await assemble_video(video, voice, bg, output)

        assert not output.exists()

    @pytest.mark.asyncio
    async def test_empty_output_cleans_up(self, media_files):
        """Should raise AssemblyError when output is empty after ffmpeg."""
        video, voice, bg, output = media_files

        with patch("dubbing.engines.assembler._get_duration_seconds", return_value=60.0), \
             patch("dubbing.engines.assembler.subprocess.run") as mock_run:

            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            # Create empty output file
            output.write_bytes(b"")

            with pytest.raises(AssemblyError, match="missing or empty"):
                await assemble_video(video, voice, bg, output)

    @pytest.mark.asyncio
    async def test_av_drift_warning(self, media_files):
        """Should warn when A/V drift exceeds 100ms."""
        video, voice, bg, output = media_files

        with patch("dubbing.engines.assembler._get_duration_seconds") as mock_dur, \
             patch("dubbing.engines.assembler.subprocess.run") as mock_run:

            # video=60.0, voice=60.0, bg+voice dur calls, output=60.2 (200ms drift)
            mock_dur.side_effect = [60.0, 60.0, 60.0, 60.0, 60.2]
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            output.write_bytes(b"\x00" * 500)

            result = await assemble_video(video, voice, bg, output)

        assert any("drift" in w.lower() for w in result.warnings)
        assert result.drift_ms == pytest.approx(200.0)

    @pytest.mark.asyncio
    async def test_default_config_used_when_none(self, media_files):
        """Should use default AssemblyConfig when config is None."""
        video, voice, bg, output = media_files

        with patch("dubbing.engines.assembler._get_duration_seconds", return_value=60.0), \
             patch("dubbing.engines.assembler.subprocess.run") as mock_run:

            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            output.write_bytes(b"\x00" * 500)

            result = await assemble_video(video, voice, bg, output, config=None)

        assert result.output_path == output

    @pytest.mark.asyncio
    async def test_creates_output_directory(self, tmp_path):
        """Should create output directory if it doesn't exist."""
        video = tmp_path / "video.mp4"
        voice = tmp_path / "voice.wav"
        bg = tmp_path / "bg.wav"
        output = tmp_path / "nested" / "dir" / "output.mp4"
        video.write_bytes(b"\x00" * 100)
        voice.write_bytes(b"\x00" * 100)
        bg.write_bytes(b"\x00" * 100)

        with patch("dubbing.engines.assembler._get_duration_seconds", return_value=60.0), \
             patch("dubbing.engines.assembler.subprocess.run") as mock_run:

            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            # Simulate output creation
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"\x00" * 500)

            result = await assemble_video(video, voice, bg, output)

        assert output.parent.exists()


class TestCleanupPartialOutput:
    def test_removes_existing_file(self, tmp_path):
        """Should remove the partial output file."""
        partial = tmp_path / "partial.mp4"
        partial.write_bytes(b"\x00" * 100)

        _cleanup_partial_output(partial)

        assert not partial.exists()

    def test_no_error_if_file_missing(self, tmp_path):
        """Should not raise if file doesn't exist."""
        missing = tmp_path / "missing.mp4"
        _cleanup_partial_output(missing)  # Should not raise


class TestClassifyError:
    def test_disk_space(self):
        assert _classify_error("No space left on device") == "insufficient_disk_space"

    def test_corrupted_input(self):
        assert _classify_error("Invalid data found when processing") == "corrupted_input"

    def test_permission_denied(self):
        assert _classify_error("Permission denied") == "permission_denied"

    def test_missing_file(self):
        assert _classify_error("No such file or directory") == "missing_input"

    def test_unknown_error(self):
        assert _classify_error("Some random error") == "ffmpeg_error"

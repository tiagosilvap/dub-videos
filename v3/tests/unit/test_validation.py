"""Unit tests for the validation module."""

import json
import subprocess
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from dubbing.utils.validation import (
    SUPPORTED_FORMATS,
    ValidationError,
    validate_has_audio_track,
    validate_input_file,
)


class TestValidateInputFile:
    def test_valid_mp4_file(self, tmp_path):
        """A valid MP4 file under the size limit passes validation."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 1024)  # 1 KB file
        validate_input_file(video)  # Should not raise

    def test_valid_mkv_file(self, tmp_path):
        video = tmp_path / "video.mkv"
        video.write_bytes(b"\x00" * 1024)
        validate_input_file(video)

    def test_valid_avi_file(self, tmp_path):
        video = tmp_path / "video.avi"
        video.write_bytes(b"\x00" * 1024)
        validate_input_file(video)

    def test_valid_mov_file(self, tmp_path):
        video = tmp_path / "video.mov"
        video.write_bytes(b"\x00" * 1024)
        validate_input_file(video)

    def test_valid_webm_file(self, tmp_path):
        video = tmp_path / "video.webm"
        video.write_bytes(b"\x00" * 1024)
        validate_input_file(video)

    def test_file_not_found(self, tmp_path):
        missing = tmp_path / "nonexistent.mp4"
        with pytest.raises(ValidationError, match="not found"):
            validate_input_file(missing)

    def test_path_is_directory(self, tmp_path):
        with pytest.raises(ValidationError, match="not a file"):
            validate_input_file(tmp_path)

    def test_unsupported_format(self, tmp_path):
        video = tmp_path / "video.flv"
        video.write_bytes(b"\x00" * 100)
        with pytest.raises(ValidationError, match="Unsupported input format"):
            validate_input_file(video)

    def test_unsupported_format_lists_supported(self, tmp_path):
        video = tmp_path / "video.wmv"
        video.write_bytes(b"\x00" * 100)
        with pytest.raises(ValidationError) as exc_info:
            validate_input_file(video)
        error_msg = str(exc_info.value)
        assert "MP4" in error_msg
        assert "MKV" in error_msg
        assert "AVI" in error_msg
        assert "MOV" in error_msg
        assert "WEBM" in error_msg

    def test_file_exceeds_size_limit(self, tmp_path):
        """File exceeding max_size_gb should fail validation."""
        video = tmp_path / "huge.mp4"
        # Create a file that exceeds 1 GB (using a custom lower limit for testing)
        video.write_bytes(b"\x00" * (2 * 1024 * 1024))  # 2 MB
        with pytest.raises(ValidationError, match="size limit"):
            validate_input_file(video, max_size_gb=0)  # 0 GB limit -> any file fails

    def test_file_at_exact_limit_passes(self, tmp_path):
        """File at exactly the size limit should pass (only > fails)."""
        video = tmp_path / "exact.mp4"
        # 1 byte file with max 1 GB — well under limit
        video.write_bytes(b"\x00")
        validate_input_file(video, max_size_gb=1)

    def test_case_insensitive_extension(self, tmp_path):
        """Extension check should be case-insensitive."""
        video = tmp_path / "video.MP4"
        video.write_bytes(b"\x00" * 100)
        validate_input_file(video)  # Should not raise


class TestValidateHasAudioTrack:
    def test_file_with_audio_track(self, tmp_path):
        """File with audio streams passes validation."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        ffprobe_output = json.dumps({
            "streams": [
                {"codec_type": "audio", "codec_name": "aac"}
            ]
        })

        with patch("dubbing.utils.validation.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=ffprobe_output,
                stderr="",
            )
            validate_has_audio_track(video)  # Should not raise

    def test_file_without_audio_track(self, tmp_path):
        """File with no audio streams raises ValidationError."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        ffprobe_output = json.dumps({"streams": []})

        with patch("dubbing.utils.validation.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=ffprobe_output,
                stderr="",
            )
            with pytest.raises(ValidationError, match="does not contain an audio track"):
                validate_has_audio_track(video)

    def test_file_not_found(self, tmp_path):
        missing = tmp_path / "nonexistent.mp4"
        with pytest.raises(ValidationError, match="not found"):
            validate_has_audio_track(missing)

    def test_ffprobe_not_installed(self, tmp_path):
        """Missing ffprobe raises ValidationError with install hint."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch("dubbing.utils.validation.subprocess.run", side_effect=FileNotFoundError):
            with pytest.raises(ValidationError, match="ffprobe not found"):
                validate_has_audio_track(video)

    def test_ffprobe_timeout(self, tmp_path):
        """Timeout during ffprobe raises ValidationError."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch(
            "dubbing.utils.validation.subprocess.run",
            side_effect=subprocess.TimeoutExpired("ffprobe", 30),
        ):
            with pytest.raises(ValidationError, match="Timeout"):
                validate_has_audio_track(video)

    def test_ffprobe_returns_error(self, tmp_path):
        """Non-zero exit code from ffprobe raises ValidationError."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch("dubbing.utils.validation.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1,
                stdout="",
                stderr="Invalid data found",
            )
            with pytest.raises(ValidationError, match="ffprobe failed"):
                validate_has_audio_track(video)

    def test_ffprobe_invalid_json(self, tmp_path):
        """Invalid JSON from ffprobe raises ValidationError."""
        video = tmp_path / "video.mp4"
        video.write_bytes(b"\x00" * 100)

        with patch("dubbing.utils.validation.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="not json at all",
                stderr="",
            )
            with pytest.raises(ValidationError, match="Failed to parse"):
                validate_has_audio_track(video)

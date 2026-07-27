"""Unit tests for the DebugReporter module."""

import json
import os
import stat
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from dubbing.debug import (
    DebugData,
    SegmentDebugData,
    _check_writable,
    generate_debug_report,
    get_debug_report_path,
)


@pytest.fixture
def sample_segment_data() -> SegmentDebugData:
    """A sample segment debug data for testing."""
    return SegmentDebugData(
        id="seg_001",
        original_start_ms=0,
        original_end_ms=5000,
        transcribed_text="Hello, this is a test.",
        translated_text="Olá, isso é um teste.",
        original_duration_ms=5000,
        synthesized_duration_ms=4800,
        pause_after_ms=500,
        speed_adjustment=1.0,
        sync_offset_ms=0,
        tools_used={
            "transcription": "whisper",
            "translation": "gpt4o",
            "synthesis": "elevenlabs",
        },
        costs={
            "transcription_brl": 0.02,
            "translation_brl": 0.01,
            "synthesis_brl": 0.03,
        },
        errors=[],
        warnings=[],
        retries=0,
    )


@pytest.fixture
def sample_debug_data(sample_segment_data: SegmentDebugData) -> DebugData:
    """A sample DebugData instance for testing."""
    return DebugData(
        input_file="video.mp4",
        pipeline_mode="full",
        total_duration_ms=15000,
        segments=[sample_segment_data],
        total_costs={
            "estimated_brl": 1.50,
            "actual_brl": 1.45,
        },
        errors=[],
        warnings=[],
    )


class TestSegmentDebugData:
    """Tests for SegmentDebugData dataclass."""

    def test_to_dict_contains_all_fields(self, sample_segment_data: SegmentDebugData):
        result = sample_segment_data.to_dict()
        assert result["id"] == "seg_001"
        assert result["original_start_ms"] == 0
        assert result["original_end_ms"] == 5000
        assert result["transcribed_text"] == "Hello, this is a test."
        assert result["translated_text"] == "Olá, isso é um teste."
        assert result["original_duration_ms"] == 5000
        assert result["synthesized_duration_ms"] == 4800
        assert result["pause_after_ms"] == 500
        assert result["speed_adjustment"] == 1.0
        assert result["sync_offset_ms"] == 0
        assert result["tools_used"]["transcription"] == "whisper"
        assert result["costs"]["transcription_brl"] == 0.02
        assert result["errors"] == []
        assert result["warnings"] == []
        assert result["retries"] == 0

    def test_defaults(self):
        seg = SegmentDebugData(id="seg_002")
        result = seg.to_dict()
        assert result["id"] == "seg_002"
        assert result["original_start_ms"] == 0
        assert result["transcribed_text"] == ""
        assert result["tools_used"] == {}
        assert result["costs"] == {}
        assert result["speed_adjustment"] == 1.0
        assert result["retries"] == 0

    def test_with_errors_and_warnings(self):
        seg = SegmentDebugData(
            id="seg_003",
            errors=["API timeout on first attempt"],
            warnings=["Speed adjustment applied: 1.2x"],
            retries=2,
        )
        result = seg.to_dict()
        assert result["errors"] == ["API timeout on first attempt"]
        assert result["warnings"] == ["Speed adjustment applied: 1.2x"]
        assert result["retries"] == 2


class TestDebugData:
    """Tests for DebugData dataclass."""

    def test_to_dict_contains_all_fields(self, sample_debug_data: DebugData):
        result = sample_debug_data.to_dict()
        assert result["input_file"] == "video.mp4"
        assert result["pipeline_mode"] == "full"
        assert result["total_duration_ms"] == 15000
        assert len(result["segments"]) == 1
        assert result["segments"][0]["id"] == "seg_001"
        assert result["total_costs"]["estimated_brl"] == 1.50
        assert result["total_costs"]["actual_brl"] == 1.45
        assert result["errors"] == []
        assert result["warnings"] == []

    def test_defaults(self):
        data = DebugData()
        result = data.to_dict()
        assert result["input_file"] == ""
        assert result["pipeline_mode"] == "full"
        assert result["total_duration_ms"] == 0
        assert result["segments"] == []
        assert result["total_costs"] == {}
        assert result["errors"] == []
        assert result["warnings"] == []

    def test_partial_data_on_failure(self):
        """Partial results are included even when pipeline fails midway."""
        seg1 = SegmentDebugData(
            id="seg_001",
            transcribed_text="Hello",
            translated_text="Olá",
        )
        seg2 = SegmentDebugData(
            id="seg_002",
            transcribed_text="World",
            # translated_text is empty — translation failed
            errors=["Translation API timeout after 3 retries"],
        )
        data = DebugData(
            input_file="lecture.mp4",
            pipeline_mode="full",
            total_duration_ms=8000,
            segments=[seg1, seg2],
            errors=["Pipeline failed at translation step"],
        )
        result = data.to_dict()
        assert len(result["segments"]) == 2
        assert result["segments"][0]["translated_text"] == "Olá"
        assert result["segments"][1]["translated_text"] == ""
        assert result["segments"][1]["errors"] == [
            "Translation API timeout after 3 retries"
        ]
        assert result["errors"] == ["Pipeline failed at translation step"]


class TestGenerateDebugReport:
    """Tests for generate_debug_report function."""

    def test_generates_valid_json_file(
        self, tmp_path: Path, sample_debug_data: DebugData
    ):
        output_path = tmp_path / "output" / "video_debug.json"
        result = generate_debug_report(sample_debug_data, output_path)

        assert result == output_path
        assert output_path.exists()

        with open(output_path, "r", encoding="utf-8") as f:
            content = json.load(f)

        assert content["input_file"] == "video.mp4"
        assert content["pipeline_mode"] == "full"
        assert len(content["segments"]) == 1

    def test_utf8_encoding(self, tmp_path: Path):
        """Verify the file is written with UTF-8 encoding and supports Unicode."""
        data = DebugData(
            input_file="vídeo_aula.mp4",
            segments=[
                SegmentDebugData(
                    id="seg_001",
                    transcribed_text="Hello, how are you?",
                    translated_text="Olá, como você está? Ação, coração, não.",
                )
            ],
        )
        output_path = tmp_path / "debug_unicode.json"
        generate_debug_report(data, output_path)

        with open(output_path, "r", encoding="utf-8") as f:
            content = f.read()

        assert "vídeo_aula.mp4" in content
        assert "Olá, como você está? Ação, coração, não." in content

    def test_4_space_indentation(self, tmp_path: Path, sample_debug_data: DebugData):
        """Verify JSON is written with 4-space indentation."""
        output_path = tmp_path / "debug_indent.json"
        generate_debug_report(sample_debug_data, output_path)

        with open(output_path, "r", encoding="utf-8") as f:
            content = f.read()

        # 4-space indent means lines start with "    " (4 spaces) for top-level keys
        lines = content.split("\n")
        # Find a line with a top-level key (like "input_file")
        indented_lines = [line for line in lines if line.startswith("    ")]
        assert len(indented_lines) > 0

        # Verify by re-parsing with expected indent
        with open(output_path, "r", encoding="utf-8") as f:
            parsed = json.load(f)
        # Re-serialize with 4-space indent and compare
        expected = json.dumps(parsed, indent=4, ensure_ascii=False)
        assert content == expected

    def test_creates_output_directory_if_not_exists(
        self, tmp_path: Path, sample_debug_data: DebugData
    ):
        """Output directory is created if it doesn't exist."""
        output_path = tmp_path / "new_dir" / "nested" / "video_debug.json"
        assert not output_path.parent.exists()

        generate_debug_report(sample_debug_data, output_path)
        assert output_path.exists()

    def test_exit_nonzero_if_directory_not_writable(self, tmp_path: Path):
        """Exit with non-zero code if output directory is not writable."""
        read_only_dir = tmp_path / "readonly"
        read_only_dir.mkdir()
        # Remove write permission
        read_only_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)

        output_path = read_only_dir / "debug.json"
        data = DebugData(input_file="test.mp4")

        try:
            with pytest.raises(SystemExit) as exc_info:
                generate_debug_report(data, output_path)
            assert exc_info.value.code == 1
        finally:
            # Restore permissions for cleanup
            read_only_dir.chmod(stat.S_IRWXU)

    def test_partial_results_on_failure(self, tmp_path: Path):
        """Partial segment data is included in report even if pipeline failed."""
        data = DebugData(
            input_file="course.mp4",
            pipeline_mode="full",
            total_duration_ms=5000,
            segments=[
                SegmentDebugData(
                    id="seg_001",
                    transcribed_text="First segment",
                    translated_text="Primeiro segmento",
                    original_duration_ms=3000,
                    synthesized_duration_ms=2800,
                ),
                SegmentDebugData(
                    id="seg_002",
                    transcribed_text="Second segment",
                    # No translation — failure mid-pipeline
                    errors=["Synthesis failed: API error"],
                ),
            ],
            errors=["Pipeline halted at synthesis step"],
        )

        output_path = tmp_path / "partial_debug.json"
        generate_debug_report(data, output_path)

        with open(output_path, "r", encoding="utf-8") as f:
            content = json.load(f)

        assert len(content["segments"]) == 2
        assert content["segments"][0]["translated_text"] == "Primeiro segmento"
        assert content["segments"][1]["errors"] == ["Synthesis failed: API error"]
        assert content["errors"] == ["Pipeline halted at synthesis step"]

    def test_empty_segments_list(self, tmp_path: Path):
        """Report with no segments is still valid JSON."""
        data = DebugData(input_file="empty.mp4")
        output_path = tmp_path / "empty_debug.json"
        generate_debug_report(data, output_path)

        with open(output_path, "r", encoding="utf-8") as f:
            content = json.load(f)

        assert content["segments"] == []

    def test_multiple_segments(self, tmp_path: Path):
        """Report with multiple segments preserves all data."""
        segments = [
            SegmentDebugData(
                id=f"seg_{i:03d}",
                original_start_ms=i * 5000,
                original_end_ms=(i + 1) * 5000,
                transcribed_text=f"Segment {i}",
                translated_text=f"Segmento {i}",
                original_duration_ms=5000,
                synthesized_duration_ms=4500 + i * 100,
                speed_adjustment=1.0 + i * 0.05,
                retries=i,
            )
            for i in range(5)
        ]
        data = DebugData(
            input_file="long_video.mp4",
            pipeline_mode="full",
            total_duration_ms=25000,
            segments=segments,
        )
        output_path = tmp_path / "multi_debug.json"
        generate_debug_report(data, output_path)

        with open(output_path, "r", encoding="utf-8") as f:
            content = json.load(f)

        assert len(content["segments"]) == 5
        for i, seg in enumerate(content["segments"]):
            assert seg["id"] == f"seg_{i:03d}"
            assert seg["retries"] == i


class TestCheckWritable:
    """Tests for the _check_writable helper."""

    def test_writable_directory(self, tmp_path: Path):
        """No exception for a writable directory."""
        output_path = tmp_path / "test.json"
        _check_writable(output_path)  # Should not raise

    def test_non_existent_parent_creates_it(self, tmp_path: Path):
        """Creates intermediate directories when they don't exist."""
        output_path = tmp_path / "a" / "b" / "c" / "test.json"
        _check_writable(output_path)
        assert output_path.parent.exists()

    def test_non_writable_directory_exits(self, tmp_path: Path):
        """Exits with code 1 for non-writable directory."""
        read_only_dir = tmp_path / "readonly"
        read_only_dir.mkdir()
        read_only_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)

        output_path = read_only_dir / "test.json"
        try:
            with pytest.raises(SystemExit) as exc_info:
                _check_writable(output_path)
            assert exc_info.value.code == 1
        finally:
            read_only_dir.chmod(stat.S_IRWXU)


class TestGetDebugReportPath:
    """Tests for get_debug_report_path function."""

    def test_standard_filename(self):
        input_file = Path("/home/user/videos/lecture.mp4")
        output_dir = Path("/home/user/output")
        result = get_debug_report_path(input_file, output_dir)
        assert result == Path("/home/user/output/lecture_debug.json")

    def test_filename_with_spaces(self):
        input_file = Path("/home/user/My Video File.mp4")
        output_dir = Path("/tmp/output")
        result = get_debug_report_path(input_file, output_dir)
        assert result == Path("/tmp/output/My Video File_debug.json")

    def test_filename_with_unicode(self):
        input_file = Path("/home/user/vídeo_aula.mp4")
        output_dir = Path("/tmp/output")
        result = get_debug_report_path(input_file, output_dir)
        assert result == Path("/tmp/output/vídeo_aula_debug.json")

    def test_filename_with_multiple_dots(self):
        input_file = Path("/home/user/my.video.file.mp4")
        output_dir = Path("/tmp/output")
        result = get_debug_report_path(input_file, output_dir)
        assert result == Path("/tmp/output/my.video.file_debug.json")

    def test_same_directory_as_input(self):
        input_file = Path("/home/user/videos/course.mkv")
        output_dir = Path("/home/user/videos")
        result = get_debug_report_path(input_file, output_dir)
        assert result == Path("/home/user/videos/course_debug.json")

"""Unit tests for checkpoint persistence, validation, and fallback logic."""

import json
from datetime import datetime
from pathlib import Path

import pytest

from dubbing.checkpoint import (
    PipelineCheckpoint,
    StepCheckpoint,
    load_checkpoint,
    save_checkpoint,
    validate_checkpoint,
)
from dubbing.models.pipeline_state import PipelineStep


@pytest.fixture
def sample_step_checkpoint():
    """Create a sample StepCheckpoint for testing."""
    return StepCheckpoint(
        step=PipelineStep.EXTRACTION,
        completed_at=datetime(2024, 6, 15, 10, 30, 0),
        output_files=["/tmp/test_audio.wav"],
        duration_seconds=12.5,
        cost_brl=0.0,
    )


@pytest.fixture
def sample_checkpoint(sample_step_checkpoint):
    """Create a sample PipelineCheckpoint for testing."""
    return PipelineCheckpoint(
        input_file="/videos/lecture.mp4",
        started_at=datetime(2024, 6, 15, 10, 0, 0),
        last_completed_step=PipelineStep.EXTRACTION,
        steps={PipelineStep.EXTRACTION: sample_step_checkpoint},
        config_hash="abc123",
    )


class TestStepCheckpoint:
    """Tests for StepCheckpoint serialization."""

    def test_to_dict(self, sample_step_checkpoint):
        result = sample_step_checkpoint.to_dict()
        assert result["step"] == "extraction"
        assert result["completed_at"] == "2024-06-15T10:30:00"
        assert result["output_files"] == ["/tmp/test_audio.wav"]
        assert result["duration_seconds"] == 12.5
        assert result["cost_brl"] == 0.0

    def test_from_dict(self):
        data = {
            "step": "transcription",
            "completed_at": "2024-06-15T11:00:00",
            "output_files": ["/tmp/transcript.json"],
            "duration_seconds": 45.2,
            "cost_brl": 0.42,
        }
        result = StepCheckpoint.from_dict(data)
        assert result.step == PipelineStep.TRANSCRIPTION
        assert result.completed_at == datetime(2024, 6, 15, 11, 0, 0)
        assert result.output_files == ["/tmp/transcript.json"]
        assert result.duration_seconds == 45.2
        assert result.cost_brl == 0.42

    def test_round_trip(self, sample_step_checkpoint):
        data = sample_step_checkpoint.to_dict()
        restored = StepCheckpoint.from_dict(data)
        assert restored.step == sample_step_checkpoint.step
        assert restored.completed_at == sample_step_checkpoint.completed_at
        assert restored.output_files == sample_step_checkpoint.output_files
        assert restored.duration_seconds == sample_step_checkpoint.duration_seconds
        assert restored.cost_brl == sample_step_checkpoint.cost_brl


class TestPipelineCheckpoint:
    """Tests for PipelineCheckpoint serialization."""

    def test_to_dict(self, sample_checkpoint):
        result = sample_checkpoint.to_dict()
        assert result["input_file"] == "/videos/lecture.mp4"
        assert result["started_at"] == "2024-06-15T10:00:00"
        assert result["last_completed_step"] == "extraction"
        assert result["config_hash"] == "abc123"
        assert "extraction" in result["steps"]

    def test_from_dict(self):
        data = {
            "input_file": "/videos/tutorial.mp4",
            "started_at": "2024-06-15T09:00:00",
            "last_completed_step": "translation",
            "steps": {
                "extraction": {
                    "step": "extraction",
                    "completed_at": "2024-06-15T09:05:00",
                    "output_files": ["/tmp/audio.wav"],
                    "duration_seconds": 10.0,
                    "cost_brl": 0.0,
                },
                "transcription": {
                    "step": "transcription",
                    "completed_at": "2024-06-15T09:10:00",
                    "output_files": ["/tmp/transcript.json"],
                    "duration_seconds": 30.0,
                    "cost_brl": 0.42,
                },
            },
            "config_hash": "xyz789",
        }
        result = PipelineCheckpoint.from_dict(data)
        assert result.input_file == "/videos/tutorial.mp4"
        assert result.last_completed_step == PipelineStep.TRANSLATION
        assert PipelineStep.EXTRACTION in result.steps
        assert PipelineStep.TRANSCRIPTION in result.steps
        assert result.config_hash == "xyz789"

    def test_from_dict_missing_config_hash(self):
        """config_hash is optional with empty string default."""
        data = {
            "input_file": "/videos/lecture.mp4",
            "started_at": "2024-06-15T10:00:00",
            "last_completed_step": "extraction",
            "steps": {},
        }
        result = PipelineCheckpoint.from_dict(data)
        assert result.config_hash == ""

    def test_round_trip(self, sample_checkpoint):
        data = sample_checkpoint.to_dict()
        restored = PipelineCheckpoint.from_dict(data)
        assert restored.input_file == sample_checkpoint.input_file
        assert restored.started_at == sample_checkpoint.started_at
        assert restored.last_completed_step == sample_checkpoint.last_completed_step
        assert restored.config_hash == sample_checkpoint.config_hash
        assert len(restored.steps) == len(sample_checkpoint.steps)


class TestSaveAndLoadCheckpoint:
    """Tests for save_checkpoint and load_checkpoint functions."""

    def test_save_and_load(self, tmp_path, sample_checkpoint):
        checkpoint_path = tmp_path / "test.checkpoint"
        save_checkpoint(sample_checkpoint, checkpoint_path)

        loaded = load_checkpoint(checkpoint_path)
        assert loaded.input_file == sample_checkpoint.input_file
        assert loaded.started_at == sample_checkpoint.started_at
        assert loaded.last_completed_step == sample_checkpoint.last_completed_step
        assert loaded.config_hash == sample_checkpoint.config_hash

    def test_save_creates_parent_directories(self, tmp_path, sample_checkpoint):
        nested_path = tmp_path / "deep" / "nested" / "dir" / "test.checkpoint"
        save_checkpoint(sample_checkpoint, nested_path)
        assert nested_path.exists()

    def test_save_produces_valid_json(self, tmp_path, sample_checkpoint):
        checkpoint_path = tmp_path / "test.checkpoint"
        save_checkpoint(sample_checkpoint, checkpoint_path)

        content = checkpoint_path.read_text(encoding="utf-8")
        data = json.loads(content)
        assert "input_file" in data
        assert "steps" in data

    def test_load_nonexistent_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_checkpoint(tmp_path / "nonexistent.checkpoint")

    def test_load_invalid_json(self, tmp_path):
        invalid_file = tmp_path / "invalid.checkpoint"
        invalid_file.write_text("not valid json {{{")
        with pytest.raises(json.JSONDecodeError):
            load_checkpoint(invalid_file)

    def test_load_invalid_structure(self, tmp_path):
        invalid_file = tmp_path / "bad.checkpoint"
        invalid_file.write_text('{"foo": "bar"}')
        with pytest.raises(KeyError):
            load_checkpoint(invalid_file)

    def test_save_with_multiple_steps(self, tmp_path):
        checkpoint = PipelineCheckpoint(
            input_file="/videos/big.mp4",
            started_at=datetime(2024, 1, 1, 12, 0, 0),
            last_completed_step=PipelineStep.TRANSLATION,
            steps={
                PipelineStep.EXTRACTION: StepCheckpoint(
                    step=PipelineStep.EXTRACTION,
                    completed_at=datetime(2024, 1, 1, 12, 5, 0),
                    output_files=["/tmp/audio.wav"],
                    duration_seconds=10.0,
                    cost_brl=0.0,
                ),
                PipelineStep.TRANSCRIPTION: StepCheckpoint(
                    step=PipelineStep.TRANSCRIPTION,
                    completed_at=datetime(2024, 1, 1, 12, 10, 0),
                    output_files=["/tmp/transcript.json"],
                    duration_seconds=30.0,
                    cost_brl=0.42,
                ),
                PipelineStep.TRANSLATION: StepCheckpoint(
                    step=PipelineStep.TRANSLATION,
                    completed_at=datetime(2024, 1, 1, 12, 20, 0),
                    output_files=["/tmp/translated.json"],
                    duration_seconds=60.0,
                    cost_brl=1.20,
                ),
            },
            config_hash="def456",
        )
        checkpoint_path = tmp_path / "multi.checkpoint"
        save_checkpoint(checkpoint, checkpoint_path)

        loaded = load_checkpoint(checkpoint_path)
        assert len(loaded.steps) == 3
        assert loaded.last_completed_step == PipelineStep.TRANSLATION


class TestValidateCheckpoint:
    """Tests for validate_checkpoint and fallback logic."""

    def test_all_files_intact(self, tmp_path):
        """When all output files exist and are non-empty, returns last step."""
        audio_file = tmp_path / "audio.wav"
        audio_file.write_text("audio content")
        transcript_file = tmp_path / "transcript.json"
        transcript_file.write_text('{"segments": []}')

        checkpoint = PipelineCheckpoint(
            input_file="/videos/test.mp4",
            started_at=datetime(2024, 1, 1),
            last_completed_step=PipelineStep.TRANSCRIPTION,
            steps={
                PipelineStep.EXTRACTION: StepCheckpoint(
                    step=PipelineStep.EXTRACTION,
                    completed_at=datetime(2024, 1, 1, 0, 5),
                    output_files=[str(audio_file)],
                    duration_seconds=5.0,
                    cost_brl=0.0,
                ),
                PipelineStep.TRANSCRIPTION: StepCheckpoint(
                    step=PipelineStep.TRANSCRIPTION,
                    completed_at=datetime(2024, 1, 1, 0, 10),
                    output_files=[str(transcript_file)],
                    duration_seconds=30.0,
                    cost_brl=0.42,
                ),
            },
        )

        result = validate_checkpoint(checkpoint)
        assert result == PipelineStep.TRANSCRIPTION

    def test_missing_file_falls_back(self, tmp_path):
        """When a later step's file is missing, falls back to the previous step."""
        audio_file = tmp_path / "audio.wav"
        audio_file.write_text("audio content")
        # transcript file does NOT exist

        checkpoint = PipelineCheckpoint(
            input_file="/videos/test.mp4",
            started_at=datetime(2024, 1, 1),
            last_completed_step=PipelineStep.TRANSCRIPTION,
            steps={
                PipelineStep.EXTRACTION: StepCheckpoint(
                    step=PipelineStep.EXTRACTION,
                    completed_at=datetime(2024, 1, 1, 0, 5),
                    output_files=[str(audio_file)],
                    duration_seconds=5.0,
                    cost_brl=0.0,
                ),
                PipelineStep.TRANSCRIPTION: StepCheckpoint(
                    step=PipelineStep.TRANSCRIPTION,
                    completed_at=datetime(2024, 1, 1, 0, 10),
                    output_files=[str(tmp_path / "nonexistent.json")],
                    duration_seconds=30.0,
                    cost_brl=0.42,
                ),
            },
        )

        result = validate_checkpoint(checkpoint)
        assert result == PipelineStep.EXTRACTION

    def test_empty_file_falls_back(self, tmp_path):
        """When a file exists but is empty, falls back to the previous step."""
        audio_file = tmp_path / "audio.wav"
        audio_file.write_text("audio content")
        empty_file = tmp_path / "transcript.json"
        empty_file.write_text("")  # empty file

        checkpoint = PipelineCheckpoint(
            input_file="/videos/test.mp4",
            started_at=datetime(2024, 1, 1),
            last_completed_step=PipelineStep.TRANSCRIPTION,
            steps={
                PipelineStep.EXTRACTION: StepCheckpoint(
                    step=PipelineStep.EXTRACTION,
                    completed_at=datetime(2024, 1, 1, 0, 5),
                    output_files=[str(audio_file)],
                    duration_seconds=5.0,
                    cost_brl=0.0,
                ),
                PipelineStep.TRANSCRIPTION: StepCheckpoint(
                    step=PipelineStep.TRANSCRIPTION,
                    completed_at=datetime(2024, 1, 1, 0, 10),
                    output_files=[str(empty_file)],
                    duration_seconds=30.0,
                    cost_brl=0.42,
                ),
            },
        )

        result = validate_checkpoint(checkpoint)
        assert result == PipelineStep.EXTRACTION

    def test_no_steps_intact_returns_none(self, tmp_path):
        """When no step has intact files, returns None."""
        checkpoint = PipelineCheckpoint(
            input_file="/videos/test.mp4",
            started_at=datetime(2024, 1, 1),
            last_completed_step=PipelineStep.EXTRACTION,
            steps={
                PipelineStep.EXTRACTION: StepCheckpoint(
                    step=PipelineStep.EXTRACTION,
                    completed_at=datetime(2024, 1, 1, 0, 5),
                    output_files=[str(tmp_path / "missing_audio.wav")],
                    duration_seconds=5.0,
                    cost_brl=0.0,
                ),
            },
        )

        result = validate_checkpoint(checkpoint)
        assert result is None

    def test_empty_output_files_treated_as_valid(self, tmp_path):
        """A step declaring no output files is treated as valid."""
        checkpoint = PipelineCheckpoint(
            input_file="/videos/test.mp4",
            started_at=datetime(2024, 1, 1),
            last_completed_step=PipelineStep.EXTRACTION,
            steps={
                PipelineStep.EXTRACTION: StepCheckpoint(
                    step=PipelineStep.EXTRACTION,
                    completed_at=datetime(2024, 1, 1, 0, 5),
                    output_files=[],  # No files declared
                    duration_seconds=5.0,
                    cost_brl=0.0,
                ),
            },
        )

        result = validate_checkpoint(checkpoint)
        assert result == PipelineStep.EXTRACTION

    def test_multiple_output_files_all_must_exist(self, tmp_path):
        """If a step has multiple output files, ALL must be intact."""
        file1 = tmp_path / "seg_001.mp3"
        file1.write_text("audio1")
        file2 = tmp_path / "seg_002.mp3"
        # file2 does NOT exist — one file missing is enough to invalidate

        audio_file = tmp_path / "audio.wav"
        audio_file.write_text("audio content")

        checkpoint = PipelineCheckpoint(
            input_file="/videos/test.mp4",
            started_at=datetime(2024, 1, 1),
            last_completed_step=PipelineStep.TRANSCRIPTION,
            steps={
                PipelineStep.EXTRACTION: StepCheckpoint(
                    step=PipelineStep.EXTRACTION,
                    completed_at=datetime(2024, 1, 1, 0, 5),
                    output_files=[str(audio_file)],
                    duration_seconds=5.0,
                    cost_brl=0.0,
                ),
                PipelineStep.TRANSCRIPTION: StepCheckpoint(
                    step=PipelineStep.TRANSCRIPTION,
                    completed_at=datetime(2024, 1, 1, 0, 10),
                    output_files=[str(file1), str(file2)],
                    duration_seconds=30.0,
                    cost_brl=0.42,
                ),
            },
        )

        result = validate_checkpoint(checkpoint)
        assert result == PipelineStep.EXTRACTION

    def test_skipped_step_stops_validation(self, tmp_path):
        """If a step in pipeline order is not in checkpoint, validation stops there."""
        audio_file = tmp_path / "audio.wav"
        audio_file.write_text("audio content")
        translation_file = tmp_path / "translated.json"
        translation_file.write_text('{"text": "hello"}')

        # Extraction exists, but Transcription is NOT in steps
        # (even though Translation is) — validation stops at the gap
        checkpoint = PipelineCheckpoint(
            input_file="/videos/test.mp4",
            started_at=datetime(2024, 1, 1),
            last_completed_step=PipelineStep.TRANSLATION,
            steps={
                PipelineStep.EXTRACTION: StepCheckpoint(
                    step=PipelineStep.EXTRACTION,
                    completed_at=datetime(2024, 1, 1, 0, 5),
                    output_files=[str(audio_file)],
                    duration_seconds=5.0,
                    cost_brl=0.0,
                ),
                # Transcription is MISSING from steps
                PipelineStep.TRANSLATION: StepCheckpoint(
                    step=PipelineStep.TRANSLATION,
                    completed_at=datetime(2024, 1, 1, 0, 20),
                    output_files=[str(translation_file)],
                    duration_seconds=60.0,
                    cost_brl=1.20,
                ),
            },
        )

        result = validate_checkpoint(checkpoint)
        assert result == PipelineStep.EXTRACTION


class TestPipelineStep:
    """Tests for PipelineStep enum."""

    def test_ordered_returns_all_steps(self):
        ordered = PipelineStep.ordered()
        assert len(ordered) == 8
        assert ordered[0] == PipelineStep.EXTRACTION
        assert ordered[-1] == PipelineStep.ASSEMBLY

    def test_order_index(self):
        assert PipelineStep.EXTRACTION.order_index == 0
        assert PipelineStep.TRANSCRIPTION.order_index == 1
        assert PipelineStep.ASSEMBLY.order_index == 7

    def test_next_step(self):
        assert PipelineStep.EXTRACTION.next_step() == PipelineStep.TRANSCRIPTION
        assert PipelineStep.SYNC.next_step() == PipelineStep.SUBTITLES
        assert PipelineStep.ASSEMBLY.next_step() is None

    def test_enum_values(self):
        assert PipelineStep.EXTRACTION.value == "extraction"
        assert PipelineStep.TRANSCRIPTION.value == "transcription"
        assert PipelineStep.SEPARATION.value == "separation"
        assert PipelineStep.TRANSLATION.value == "translation"
        assert PipelineStep.SYNTHESIS.value == "synthesis"
        assert PipelineStep.SYNC.value == "sync"
        assert PipelineStep.SUBTITLES.value == "subtitles"
        assert PipelineStep.ASSEMBLY.value == "assembly"

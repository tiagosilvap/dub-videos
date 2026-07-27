"""Checkpoint persistence and resume logic.

Provides data models and functions for persisting pipeline state to JSON,
loading it back, and validating that referenced output files are intact.
Implements fallback logic: if checkpoint files are missing, falls back to
the latest step whose output files are all present and non-empty.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from dubbing.models.pipeline_state import PipelineStep


@dataclass
class StepCheckpoint:
    """Checkpoint data for a single completed pipeline step.

    Attributes:
        step: The pipeline step that was completed.
        completed_at: ISO-8601 timestamp when the step finished.
        output_files: Paths to files produced by this step.
        duration_seconds: How long the step took to execute.
        cost_brl: Actual cost incurred for this step in BRL.
    """

    step: PipelineStep
    completed_at: datetime
    output_files: list[str]
    duration_seconds: float
    cost_brl: float

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "step": self.step.value,
            "completed_at": self.completed_at.isoformat(),
            "output_files": self.output_files,
            "duration_seconds": self.duration_seconds,
            "cost_brl": self.cost_brl,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StepCheckpoint":
        """Deserialize from a dictionary."""
        return cls(
            step=PipelineStep(data["step"]),
            completed_at=datetime.fromisoformat(data["completed_at"]),
            output_files=data["output_files"],
            duration_seconds=data["duration_seconds"],
            cost_brl=data["cost_brl"],
        )


@dataclass
class PipelineCheckpoint:
    """Full pipeline checkpoint state.

    Tracks all completed steps with their output files, allowing
    the pipeline to resume from where it left off.

    Attributes:
        input_file: Path to the original input video file.
        started_at: When the pipeline run was initiated.
        last_completed_step: The most recent step that completed successfully.
        steps: Mapping of completed steps to their checkpoint data.
        config_hash: Hash of the config used, to detect configuration changes.
    """

    input_file: str
    started_at: datetime
    last_completed_step: PipelineStep
    steps: dict[PipelineStep, StepCheckpoint] = field(default_factory=dict)
    config_hash: str = ""

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "input_file": self.input_file,
            "started_at": self.started_at.isoformat(),
            "last_completed_step": self.last_completed_step.value,
            "steps": {
                step.value: checkpoint.to_dict()
                for step, checkpoint in self.steps.items()
            },
            "config_hash": self.config_hash,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PipelineCheckpoint":
        """Deserialize from a dictionary."""
        steps = {
            PipelineStep(step_value): StepCheckpoint.from_dict(step_data)
            for step_value, step_data in data["steps"].items()
        }
        return cls(
            input_file=data["input_file"],
            started_at=datetime.fromisoformat(data["started_at"]),
            last_completed_step=PipelineStep(data["last_completed_step"]),
            steps=steps,
            config_hash=data.get("config_hash", ""),
        )


def save_checkpoint(checkpoint: PipelineCheckpoint, path: Path) -> None:
    """Save a pipeline checkpoint to a JSON file.

    Args:
        checkpoint: The checkpoint to persist.
        path: File path to write the JSON checkpoint.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(checkpoint.to_dict(), f, indent=2, ensure_ascii=False)


def load_checkpoint(path: Path) -> PipelineCheckpoint:
    """Load a pipeline checkpoint from a JSON file.

    Args:
        path: File path to the JSON checkpoint.

    Returns:
        The deserialized PipelineCheckpoint.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
        ValueError: If the JSON structure is invalid.
        KeyError: If required keys are missing.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return PipelineCheckpoint.from_dict(data)


def validate_checkpoint(checkpoint: PipelineCheckpoint) -> PipelineStep | None:
    """Validate a checkpoint by checking that output files exist and are non-empty.

    Iterates through completed steps in pipeline order and returns the latest
    step whose output files are ALL intact (present and non-empty). If some
    step's files are missing or empty, falls back to the latest earlier step
    whose files are all intact.

    Args:
        checkpoint: The pipeline checkpoint to validate.

    Returns:
        The latest PipelineStep with all intact output files, or None if no
        steps have intact files.
    """
    latest_valid_step: PipelineStep | None = None

    for step in PipelineStep.ordered():
        if step not in checkpoint.steps:
            # Step not completed — can't go further
            break

        step_checkpoint = checkpoint.steps[step]
        if _all_files_intact(step_checkpoint.output_files):
            latest_valid_step = step
        else:
            # This step's files are missing/empty — stop looking forward
            # (later steps may depend on this one)
            break

    return latest_valid_step


def _all_files_intact(file_paths: list[str]) -> bool:
    """Check that all file paths exist and are non-empty.

    Args:
        file_paths: List of file path strings to check.

    Returns:
        True if all files exist and have non-zero size, False otherwise.
    """
    if not file_paths:
        # No output files declared — treat as valid (step produces no artifacts)
        return True

    for file_path in file_paths:
        p = Path(file_path)
        if not p.exists():
            return False
        if p.stat().st_size == 0:
            return False

    return True

"""Structured logging setup.

Provides structured logging with ISO-8601 timestamps, severity levels,
step names, and event descriptions. Supports simultaneous console and
file output.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal


class StructuredFormatter(logging.Formatter):
    """Formatter that produces structured log lines.

    Format: ISO-8601 timestamp | SEVERITY | step_name | message

    Every log entry contains:
    - ISO-8601 timestamp (with timezone)
    - Severity level (INFO, WARN, ERROR)
    - Step name (from the logger name or extra field)
    - Event description (the log message)
    """

    def format(self, record: logging.LogRecord) -> str:
        # ISO-8601 timestamp with timezone
        timestamp = datetime.fromtimestamp(
            record.created, tz=timezone.utc
        ).isoformat()

        # Normalize severity level names
        level = record.levelname
        if level == "WARNING":
            level = "WARN"

        # Step name from extra field or logger name
        step_name = getattr(record, "step_name", None) or record.name

        # Format the message
        message = record.getMessage()

        return f"{timestamp} | {level} | {step_name} | {message}"


class PlainFormatter(logging.Formatter):
    """Simple plain-text formatter with ISO-8601 timestamps."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(
            record.created, tz=timezone.utc
        ).isoformat()

        level = record.levelname
        if level == "WARNING":
            level = "WARN"

        message = record.getMessage()
        return f"{timestamp} [{level}] {message}"


def setup_logging(
    level: str = "INFO",
    format_type: Literal["structured", "plain"] = "structured",
    log_file_path: Path | None = None,
) -> None:
    """Configure the root logger with structured output.

    Sets up logging to both console (stderr) and optionally a file.
    Both handlers use the same formatter.

    Args:
        level: Logging level (DEBUG, INFO, WARN/WARNING, ERROR).
        format_type: Formatter type - "structured" or "plain".
        log_file_path: Optional path to a log file for simultaneous file output.
    """
    # Normalize level
    level_upper = level.upper()
    if level_upper == "WARN":
        level_upper = "WARNING"

    numeric_level = getattr(logging, level_upper, logging.INFO)

    # Select formatter
    if format_type == "structured":
        formatter = StructuredFormatter()
    else:
        formatter = PlainFormatter()

    # Get root logger and clear existing handlers
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    root_logger.handlers.clear()

    # Console handler (stderr)
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler (if path provided)
    if log_file_path is not None:
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(
            str(log_file_path), mode="a", encoding="utf-8"
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)


def get_logger(step_name: str) -> logging.Logger:
    """Get a logger configured for a specific pipeline step.

    The returned logger includes the step name in all log entries
    when using the StructuredFormatter.

    Args:
        step_name: Name of the pipeline step (e.g., "transcription", "sync").

    Returns:
        A Logger instance configured with the step name.
    """
    logger = logging.getLogger(f"dubbing.{step_name}")
    return logger


class StepLoggerAdapter(logging.LoggerAdapter):
    """Logger adapter that injects step_name into log records.

    Use this when you need the step_name to appear in the structured
    formatter's output regardless of the logger name.
    """

    def process(
        self, msg: str, kwargs: dict
    ) -> tuple[str, dict]:
        extra = kwargs.get("extra", {})
        extra["step_name"] = self.extra.get("step_name", "unknown")
        kwargs["extra"] = extra
        return msg, kwargs


def get_step_logger(step_name: str) -> StepLoggerAdapter:
    """Get a logger adapter that always includes the step name.

    Args:
        step_name: Name of the pipeline step.

    Returns:
        A StepLoggerAdapter that injects step_name into every record.
    """
    logger = logging.getLogger(f"dubbing.{step_name}")
    return StepLoggerAdapter(logger, {"step_name": step_name})

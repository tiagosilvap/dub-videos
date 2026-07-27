"""Unit tests for the logging module."""

import logging
import re
from pathlib import Path

import pytest

from dubbing.utils.logging import (
    PlainFormatter,
    StepLoggerAdapter,
    StructuredFormatter,
    get_logger,
    get_step_logger,
    setup_logging,
)


class TestStructuredFormatter:
    def test_format_contains_iso8601_timestamp(self):
        formatter = StructuredFormatter()
        record = logging.LogRecord(
            name="dubbing.test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="test message",
            args=None,
            exc_info=None,
        )
        output = formatter.format(record)
        # ISO-8601 timestamp pattern
        assert re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", output)

    def test_format_contains_severity_level(self):
        formatter = StructuredFormatter()
        record = logging.LogRecord(
            name="dubbing.test",
            level=logging.ERROR,
            pathname="",
            lineno=0,
            msg="error occurred",
            args=None,
            exc_info=None,
        )
        output = formatter.format(record)
        assert "| ERROR |" in output

    def test_warning_normalized_to_warn(self):
        formatter = StructuredFormatter()
        record = logging.LogRecord(
            name="dubbing.test",
            level=logging.WARNING,
            pathname="",
            lineno=0,
            msg="watch out",
            args=None,
            exc_info=None,
        )
        output = formatter.format(record)
        assert "| WARN |" in output
        assert "| WARNING |" not in output

    def test_format_contains_step_name(self):
        formatter = StructuredFormatter()
        record = logging.LogRecord(
            name="dubbing.transcription",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="started",
            args=None,
            exc_info=None,
        )
        output = formatter.format(record)
        assert "| dubbing.transcription |" in output

    def test_format_contains_message(self):
        formatter = StructuredFormatter()
        record = logging.LogRecord(
            name="dubbing.test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="processing segment 42",
            args=None,
            exc_info=None,
        )
        output = formatter.format(record)
        assert "processing segment 42" in output

    def test_format_uses_extra_step_name_if_present(self):
        formatter = StructuredFormatter()
        record = logging.LogRecord(
            name="dubbing.test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="hello",
            args=None,
            exc_info=None,
        )
        record.step_name = "synthesis"
        output = formatter.format(record)
        assert "| synthesis |" in output

    def test_format_full_structure(self):
        formatter = StructuredFormatter()
        record = logging.LogRecord(
            name="dubbing.sync",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="segment aligned",
            args=None,
            exc_info=None,
        )
        output = formatter.format(record)
        parts = output.split(" | ")
        assert len(parts) == 4
        # timestamp | level | step_name | message
        assert parts[1] == "INFO"
        assert parts[2] == "dubbing.sync"
        assert parts[3] == "segment aligned"


class TestPlainFormatter:
    def test_format_contains_timestamp_and_level(self):
        formatter = PlainFormatter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="plain message",
            args=None,
            exc_info=None,
        )
        output = formatter.format(record)
        assert "[INFO]" in output
        assert "plain message" in output
        assert re.match(r"\d{4}-\d{2}-\d{2}T", output)


class TestSetupLogging:
    def test_setup_creates_console_handler(self):
        setup_logging(level="INFO", format_type="structured")
        root = logging.getLogger()
        assert len(root.handlers) >= 1
        assert root.level == logging.INFO

    def test_setup_with_file_handler(self, tmp_path):
        log_file = tmp_path / "test.log"
        setup_logging(level="DEBUG", format_type="structured", log_file_path=log_file)

        root = logging.getLogger()
        assert len(root.handlers) == 2
        assert root.level == logging.DEBUG

        # Write something and verify it appears in the file
        test_logger = logging.getLogger("dubbing.test_file")
        test_logger.info("file test message")

        assert log_file.exists()
        content = log_file.read_text()
        assert "file test message" in content

    def test_setup_normalizes_warn_level(self):
        setup_logging(level="WARN", format_type="plain")
        root = logging.getLogger()
        assert root.level == logging.WARNING

    def test_setup_creates_parent_dirs(self, tmp_path):
        log_file = tmp_path / "nested" / "dir" / "app.log"
        setup_logging(level="INFO", log_file_path=log_file)
        # Should not raise, directory created
        logger = logging.getLogger("dubbing.test_nested")
        logger.info("nested dir test")
        assert log_file.exists()

    def teardown_method(self):
        """Clean up root logger handlers after each test."""
        root = logging.getLogger()
        root.handlers.clear()


class TestGetLogger:
    def test_returns_named_logger(self):
        logger = get_logger("transcription")
        assert logger.name == "dubbing.transcription"

    def test_logger_is_reusable(self):
        logger1 = get_logger("sync")
        logger2 = get_logger("sync")
        assert logger1 is logger2


class TestStepLoggerAdapter:
    def test_step_name_injected_into_records(self, tmp_path):
        setup_logging(level="DEBUG", format_type="structured", log_file_path=tmp_path / "test.log")
        adapter = get_step_logger("extraction")
        adapter.info("extracting audio")

        content = (tmp_path / "test.log").read_text()
        assert "extraction" in content
        assert "extracting audio" in content

        # Clean up
        logging.getLogger().handlers.clear()

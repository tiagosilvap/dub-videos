"""Unit tests for the Click CLI entry point.

Tests all CLI flags, defaults, error messages, help output, and exit codes.
Uses click.testing.CliRunner for isolated CLI invocation.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner

from dubbing.cli import main
from dubbing.pipeline import PipelineError, PipelineOptions


@pytest.fixture
def runner():
    """Create a CliRunner instance for CLI testing."""
    return CliRunner()


@pytest.fixture
def tmp_video(tmp_path):
    """Create a temporary video file for testing."""
    video = tmp_path / "test_video.mp4"
    video.write_bytes(b"fake video content")
    return video


@pytest.fixture
def tmp_config(tmp_path):
    """Create a minimal valid config file."""
    config = tmp_path / "config.yaml"
    config.write_text(dedent("""\
        pipeline:
          max_segment_words: 80
          min_pause_ms: 300
          max_file_size_gb: 10
          parallel_synthesis_workers: 5

        providers:
          transcription:
            name: whisper
            api_key: test-openai-key
            model: whisper-1
            language: en
          translation:
            name: gpt4o
            api_key: test-openai-key
            model: gpt-4o
            temperature: 0.3
            max_context_segments: 3
          synthesis:
            name: elevenlabs
            api_key: test-elevenlabs-key
            voices:
              masculina: "voice-id-m"
              feminina: "voice-id-f"
            model: eleven_multilingual_v2
            output_format: mp3_44100_128
          separator:
            name: demucs
            model: htdemucs
            device: cpu

        sync:
          max_speed_factor: 1.25

        assembly:
          output_format: mp4
          embed_subtitles: true

        costs:
          whisper_per_minute: 0.20
          gpt4o_per_1k_input_tokens: 0.0175
          gpt4o_per_1k_output_tokens: 0.07
          elevenlabs_per_1k_chars: 0.30
          usd_to_brl: 5.50

        retry:
          max_attempts: 3
          base_delay_seconds: 2
          transient_status_codes: [429, 500, 502, 503]

        logging:
          level: INFO
          format: structured
    """))
    return config


class TestHelpOption:
    """Test --help flag behavior (Requirement 15.8)."""

    def test_help_exits_with_zero(self, runner):
        """--help should display usage and exit 0."""
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0

    def test_help_shows_input_file_argument(self, runner):
        """--help should mention the INPUT_FILE argument."""
        result = runner.invoke(main, ["--help"])
        assert "INPUT_FILE" in result.output

    def test_help_shows_output_option(self, runner):
        """--help should show --output / -o option."""
        result = runner.invoke(main, ["--help"])
        assert "--output" in result.output
        assert "-o" in result.output

    def test_help_shows_voz_option(self, runner):
        """--help should show --voz option with choices."""
        result = runner.invoke(main, ["--help"])
        assert "--voz" in result.output
        assert "masculina" in result.output
        assert "feminina" in result.output

    def test_help_shows_apenas_legendas_option(self, runner):
        """--help should show --apenas-legendas option."""
        result = runner.invoke(main, ["--help"])
        assert "--apenas-legendas" in result.output

    def test_help_shows_debug_option(self, runner):
        """--help should show --debug option."""
        result = runner.invoke(main, ["--help"])
        assert "--debug" in result.output

    def test_help_shows_manter_temp_option(self, runner):
        """--help should show --manter-temp option."""
        result = runner.invoke(main, ["--help"])
        assert "--manter-temp" in result.output

    def test_help_shows_config_option(self, runner):
        """--help should show --config option."""
        result = runner.invoke(main, ["--help"])
        assert "--config" in result.output


class TestMissingRequiredArgument:
    """Test behavior when required INPUT_FILE is missing (Requirement 15.10)."""

    def test_missing_input_file_exit_code_2(self, runner):
        """Missing required argument should exit with code 2."""
        result = runner.invoke(main, [])
        assert result.exit_code == 2

    def test_missing_input_file_error_message(self, runner):
        """Missing required argument should produce an error message."""
        result = runner.invoke(main, [])
        assert "Missing argument" in result.output or "Error" in result.output


class TestInvalidFlags:
    """Test behavior with unrecognized/invalid flags (Requirement 15.9)."""

    def test_unrecognized_flag_exit_code_2(self, runner, tmp_video):
        """Unrecognized flag should exit with code 2."""
        result = runner.invoke(main, [str(tmp_video), "--invalid-flag"])
        assert result.exit_code == 2

    def test_unrecognized_flag_error_message(self, runner, tmp_video):
        """Unrecognized flag should produce error mentioning the flag."""
        result = runner.invoke(main, [str(tmp_video), "--invalid-flag"])
        # Click outputs "No such option: --invalid-flag"
        assert "invalid-flag" in result.output or "no such option" in result.output.lower()


class TestInvalidVozValue:
    """Test behavior with invalid --voz value (Requirement 15.11)."""

    def test_invalid_voz_exit_code_2(self, runner, tmp_video):
        """Invalid --voz value should exit with code 2."""
        result = runner.invoke(main, [str(tmp_video), "--voz", "robotica"])
        assert result.exit_code == 2

    def test_invalid_voz_lists_accepted_values(self, runner, tmp_video):
        """Invalid --voz value should list accepted values in error."""
        result = runner.invoke(main, [str(tmp_video), "--voz", "robotica"])
        assert "masculina" in result.output
        assert "feminina" in result.output


class TestInputFileValidation:
    """Test that non-existent input file triggers error (Requirement 15.1)."""

    def test_nonexistent_file_exit_code_2(self, runner):
        """Non-existent input file path should exit with code 2."""
        result = runner.invoke(main, ["/nonexistent/path/video.mp4"])
        assert result.exit_code == 2

    def test_nonexistent_file_error_message(self, runner):
        """Non-existent input file should mention the path in error."""
        result = runner.invoke(main, ["/nonexistent/path/video.mp4"])
        # Click will output a "does not exist" type error
        assert "does not exist" in result.output.lower() or "not exist" in result.output.lower()


class TestOutputDirectoryCreation:
    """Test that --output creates directories if they don't exist (Requirement 15.12)."""

    @patch("dubbing.cli._load_pipeline_config")
    @patch("dubbing.cli._init_providers")
    def test_output_directory_created(
        self, mock_init_providers, mock_load_config, runner, tmp_video, tmp_path
    ):
        """--output with non-existent directory should create it."""
        new_dir = tmp_path / "new" / "nested" / "output"

        # Create a dummy config file so Click doesn't reject exists=True
        dummy_config = tmp_path / "dummy_cfg.yaml"
        dummy_config.write_text("pipeline: {}")

        # Mock config and providers to avoid actual pipeline execution
        mock_config = MagicMock()
        mock_config.costs = MagicMock()
        mock_load_config.return_value = mock_config

        mock_pipeline_result = MagicMock()
        mock_pipeline_result.output_path = new_dir / "output.mp4"
        mock_pipeline_result.cost_report = MagicMock()
        mock_pipeline_result.cost_report.total_actual_brl = 0.0
        mock_pipeline_result.cost_report.warnings = []
        mock_pipeline_result.warnings = []
        mock_pipeline_result.failed_segments = []

        mock_transcriber = MagicMock()
        mock_translator = MagicMock()
        mock_synthesizer = MagicMock()
        mock_separator = MagicMock()
        mock_init_providers.return_value = (
            mock_transcriber, mock_translator, mock_synthesizer, mock_separator
        )

        with patch("dubbing.cli.DubbingPipeline") as MockPipeline:
            mock_pipeline = MagicMock()
            mock_pipeline.run = AsyncMock(return_value=mock_pipeline_result)
            mock_pipeline.cost_estimator = MagicMock()
            mock_pipeline.cost_estimator.report_actual = MagicMock()
            MockPipeline.return_value = mock_pipeline

            result = runner.invoke(main, [
                str(tmp_video), "--output", str(new_dir),
                "--config", str(dummy_config),
            ], catch_exceptions=False)

        # The directory should have been created (the CLI creates it before pipeline runs)
        assert new_dir.exists()


class TestDefaultValues:
    """Test default values for optional arguments."""

    @patch("dubbing.cli._load_pipeline_config")
    @patch("dubbing.cli._init_providers")
    def test_default_voz_is_masculina(
        self, mock_init_providers, mock_load_config, runner, tmp_video, tmp_path
    ):
        """Default --voz should be masculina."""
        mock_config = MagicMock()
        mock_config.costs = MagicMock()
        mock_load_config.return_value = mock_config

        mock_pipeline_result = MagicMock()
        mock_pipeline_result.output_path = tmp_path / "output.mp4"
        mock_pipeline_result.cost_report = MagicMock()
        mock_pipeline_result.cost_report.total_actual_brl = 0.0
        mock_pipeline_result.cost_report.warnings = []
        mock_pipeline_result.warnings = []
        mock_pipeline_result.failed_segments = []

        mock_init_providers.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())

        with patch("dubbing.cli.DubbingPipeline") as MockPipeline:
            mock_pipeline = MagicMock()
            mock_pipeline.run = AsyncMock(return_value=mock_pipeline_result)
            mock_pipeline.cost_estimator = MagicMock()
            mock_pipeline.cost_estimator.report_actual = MagicMock()
            MockPipeline.return_value = mock_pipeline

            runner.invoke(main, [str(tmp_video)])

            # Verify PipelineOptions was created with voice="masculina"
            call_kwargs = MockPipeline.call_args
            options = call_kwargs[1]["options"] if "options" in call_kwargs[1] else call_kwargs[0][1]
            # Options is passed as keyword arg
            pipeline_options = None
            for arg in call_kwargs[0]:
                if isinstance(arg, PipelineOptions):
                    pipeline_options = arg
                    break
            if pipeline_options is None and "options" in (call_kwargs[1] or {}):
                pipeline_options = call_kwargs[1]["options"]

            # The pipeline is constructed with the options; check via the constructor
            # PipelineOptions created in cli.py will have voice="masculina"
            # We verify by checking the call args to DubbingPipeline
            _, kwargs = MockPipeline.call_args
            assert kwargs["options"].voice == "masculina"

    @patch("dubbing.cli._load_pipeline_config")
    @patch("dubbing.cli._init_providers")
    def test_default_output_is_input_directory(
        self, mock_init_providers, mock_load_config, runner, tmp_video, tmp_path
    ):
        """Default output directory should be the same as input file directory."""
        mock_config = MagicMock()
        mock_config.costs = MagicMock()
        mock_load_config.return_value = mock_config

        mock_pipeline_result = MagicMock()
        mock_pipeline_result.output_path = tmp_path / "output.mp4"
        mock_pipeline_result.cost_report = MagicMock()
        mock_pipeline_result.cost_report.total_actual_brl = 0.0
        mock_pipeline_result.cost_report.warnings = []
        mock_pipeline_result.warnings = []
        mock_pipeline_result.failed_segments = []

        mock_init_providers.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())

        with patch("dubbing.cli.DubbingPipeline") as MockPipeline:
            mock_pipeline = MagicMock()
            mock_pipeline.run = AsyncMock(return_value=mock_pipeline_result)
            mock_pipeline.cost_estimator = MagicMock()
            mock_pipeline.cost_estimator.report_actual = MagicMock()
            MockPipeline.return_value = mock_pipeline

            runner.invoke(main, [str(tmp_video)])

            # Verify pipeline.run was called with the input file's parent as output_dir
            mock_pipeline.run.assert_called_once()
            call_args = mock_pipeline.run.call_args[0]
            output_dir = call_args[1]
            assert output_dir == tmp_video.parent.resolve()


class TestPipelineErrorHandling:
    """Test CLI exit code 1 on pipeline runtime errors."""

    @patch("dubbing.cli._load_pipeline_config")
    @patch("dubbing.cli._init_providers")
    def test_pipeline_error_exits_with_code_1(
        self, mock_init_providers, mock_load_config, runner, tmp_video
    ):
        """PipelineError should result in exit code 1."""
        mock_config = MagicMock()
        mock_config.costs = MagicMock()
        mock_load_config.return_value = mock_config
        mock_init_providers.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())

        with patch("dubbing.cli.DubbingPipeline") as MockPipeline:
            mock_pipeline = MagicMock()
            mock_pipeline.run = AsyncMock(
                side_effect=PipelineError(
                    message="API key invalid",
                    step="transcription",
                    remediation="Check API key validity",
                )
            )
            MockPipeline.return_value = mock_pipeline

            result = runner.invoke(main, [str(tmp_video)])
            assert result.exit_code == 1

    @patch("dubbing.cli._load_pipeline_config")
    @patch("dubbing.cli._init_providers")
    def test_pipeline_error_shows_step_and_message(
        self, mock_init_providers, mock_load_config, runner, tmp_video
    ):
        """PipelineError output should include step and remediation."""
        mock_config = MagicMock()
        mock_config.costs = MagicMock()
        mock_load_config.return_value = mock_config
        mock_init_providers.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())

        with patch("dubbing.cli.DubbingPipeline") as MockPipeline:
            mock_pipeline = MagicMock()
            mock_pipeline.run = AsyncMock(
                side_effect=PipelineError(
                    message="API key invalid",
                    step="transcription",
                    remediation="Check API key validity",
                )
            )
            MockPipeline.return_value = mock_pipeline

            result = runner.invoke(main, [str(tmp_video)])
            assert "transcription" in result.output
            assert "API key invalid" in result.output
            assert "Check API key validity" in result.output


class TestConfigOption:
    """Test --config option behavior (Requirement 15.7)."""

    def test_nonexistent_config_file_exit_code_2(self, runner, tmp_video):
        """--config with non-existent file should exit with code 2."""
        result = runner.invoke(main, [
            str(tmp_video), "--config", "/nonexistent/config.yaml"
        ])
        assert result.exit_code == 2

    def test_nonexistent_config_file_error_message(self, runner, tmp_video):
        """--config with non-existent file should mention the path."""
        result = runner.invoke(main, [
            str(tmp_video), "--config", "/nonexistent/config.yaml"
        ])
        assert "does not exist" in result.output.lower() or "not exist" in result.output.lower()


class TestVozOption:
    """Test --voz option with valid values (Requirement 15.3)."""

    @patch("dubbing.cli._load_pipeline_config")
    @patch("dubbing.cli._init_providers")
    def test_voz_feminina_accepted(
        self, mock_init_providers, mock_load_config, runner, tmp_video
    ):
        """--voz feminina should be accepted without error."""
        mock_config = MagicMock()
        mock_config.costs = MagicMock()
        mock_load_config.return_value = mock_config

        mock_pipeline_result = MagicMock()
        mock_pipeline_result.output_path = Path("/tmp/output.mp4")
        mock_pipeline_result.cost_report = MagicMock()
        mock_pipeline_result.cost_report.total_actual_brl = 0.0
        mock_pipeline_result.cost_report.warnings = []
        mock_pipeline_result.warnings = []
        mock_pipeline_result.failed_segments = []

        mock_init_providers.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())

        with patch("dubbing.cli.DubbingPipeline") as MockPipeline:
            mock_pipeline = MagicMock()
            mock_pipeline.run = AsyncMock(return_value=mock_pipeline_result)
            mock_pipeline.cost_estimator = MagicMock()
            mock_pipeline.cost_estimator.report_actual = MagicMock()
            MockPipeline.return_value = mock_pipeline

            result = runner.invoke(main, [str(tmp_video), "--voz", "feminina"])
            # Should not exit with code 2 (usage error)
            assert result.exit_code != 2

    @patch("dubbing.cli._load_pipeline_config")
    @patch("dubbing.cli._init_providers")
    def test_voz_masculina_accepted(
        self, mock_init_providers, mock_load_config, runner, tmp_video
    ):
        """--voz masculina should be accepted without error."""
        mock_config = MagicMock()
        mock_config.costs = MagicMock()
        mock_load_config.return_value = mock_config

        mock_pipeline_result = MagicMock()
        mock_pipeline_result.output_path = Path("/tmp/output.mp4")
        mock_pipeline_result.cost_report = MagicMock()
        mock_pipeline_result.cost_report.total_actual_brl = 0.0
        mock_pipeline_result.cost_report.warnings = []
        mock_pipeline_result.warnings = []
        mock_pipeline_result.failed_segments = []

        mock_init_providers.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())

        with patch("dubbing.cli.DubbingPipeline") as MockPipeline:
            mock_pipeline = MagicMock()
            mock_pipeline.run = AsyncMock(return_value=mock_pipeline_result)
            mock_pipeline.cost_estimator = MagicMock()
            mock_pipeline.cost_estimator.report_actual = MagicMock()
            MockPipeline.return_value = mock_pipeline

            result = runner.invoke(main, [str(tmp_video), "--voz", "masculina"])
            assert result.exit_code != 2


class TestApenasLegendasOption:
    """Test --apenas-legendas option (Requirement 15.4)."""

    @patch("dubbing.cli._load_pipeline_config")
    @patch("dubbing.cli._init_providers")
    def test_apenas_legendas_sets_subtitles_only(
        self, mock_init_providers, mock_load_config, runner, tmp_video
    ):
        """--apenas-legendas should set subtitles_only=True in pipeline options."""
        mock_config = MagicMock()
        mock_config.costs = MagicMock()
        mock_load_config.return_value = mock_config

        mock_pipeline_result = MagicMock()
        mock_pipeline_result.output_path = Path("/tmp/output.srt")
        mock_pipeline_result.cost_report = MagicMock()
        mock_pipeline_result.cost_report.total_actual_brl = 0.0
        mock_pipeline_result.cost_report.warnings = []
        mock_pipeline_result.warnings = []
        mock_pipeline_result.failed_segments = []

        mock_init_providers.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())

        with patch("dubbing.cli.DubbingPipeline") as MockPipeline:
            mock_pipeline = MagicMock()
            mock_pipeline.run = AsyncMock(return_value=mock_pipeline_result)
            mock_pipeline.cost_estimator = MagicMock()
            mock_pipeline.cost_estimator.report_actual = MagicMock()
            MockPipeline.return_value = mock_pipeline

            runner.invoke(main, [str(tmp_video), "--apenas-legendas"])

            _, kwargs = MockPipeline.call_args
            assert kwargs["options"].subtitles_only is True


class TestInputWithSpecialChars:
    """Test that input file path supports special characters (Requirement 15.1)."""

    def test_path_with_spaces(self, runner, tmp_path):
        """Input file with spaces in path should be accepted."""
        video = tmp_path / "my video file.mp4"
        video.write_bytes(b"fake video")

        # Should not exit code 2 (argument parsing error)
        # It may exit 1 due to config not found, but not 2
        result = runner.invoke(main, [str(video)])
        # Should not fail on argument parsing
        assert result.exit_code != 2 or "Missing argument" not in (result.output or "")

    def test_path_with_unicode(self, runner, tmp_path):
        """Input file with unicode characters in path should be accepted."""
        video = tmp_path / "vídeo_técnico_ação.mp4"
        video.write_bytes(b"fake video")

        result = runner.invoke(main, [str(video)])
        # Should not fail on argument parsing (might fail on config loading)
        assert "Missing argument" not in (result.output or "")

"""Unit tests for the pipeline orchestrator.

Tests the pipeline's state management, step execution flow,
temp file handling, checkpoint logic, and subtitles-only mode.
Uses mocked providers to isolate orchestration logic.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from dubbing.checkpoint import PipelineCheckpoint, StepCheckpoint, save_checkpoint
from dubbing.config import (
    AssemblyConfig,
    CostRates,
    FullPipelineConfig,
    LoggingConfig,
    PipelineConfig,
    ProvidersConfig,
    RetryConfig,
    SeparatorConfig,
    SyncConfig,
    SynthesisConfig,
    TranscriptionConfig,
    TranslationConfig,
)
from dubbing.interfaces.separator import SeparationResult
from dubbing.models.cost_report import CostReport
from dubbing.models.pipeline_state import PipelineStep
from dubbing.models.segment import Segment, SynthesizedSegment, TranscriptionResult
from dubbing.pipeline import (
    DubbingPipeline,
    PipelineError,
    PipelineOptions,
    PipelineResult,
)


# --- Fixtures ---


def _make_config() -> FullPipelineConfig:
    """Create a minimal valid configuration for testing."""
    return FullPipelineConfig(
        pipeline=PipelineConfig(parallel_synthesis_workers=2),
        providers=ProvidersConfig(
            transcription=TranscriptionConfig(name="whisper", api_key="test-key"),
            translation=TranslationConfig(name="gpt4o", api_key="test-key"),
            synthesis=SynthesisConfig(
                name="elevenlabs",
                api_key="test-key",
                voices={"masculina": "voice-id-m", "feminina": "voice-id-f"},
            ),
            separator=SeparatorConfig(name="demucs"),
        ),
        sync=SyncConfig(),
        assembly=AssemblyConfig(),
        costs=CostRates(),
        retry=RetryConfig(),
        logging=LoggingConfig(),
    )


def _make_segments(count: int = 3) -> list[Segment]:
    """Create test segments."""
    segments = []
    for i in range(count):
        segments.append(
            Segment(
                id=f"seg_{i:03d}",
                start_ms=i * 5000,
                end_ms=(i + 1) * 5000 - 500,
                text=f"This is segment number {i} with some text content.",
            )
        )
    return segments


def _make_transcription_result(segments: list[Segment] | None = None) -> TranscriptionResult:
    """Create a test transcription result."""
    if segments is None:
        segments = _make_segments()
    return TranscriptionResult(
        source_language="en",
        segments=segments,
        total_duration_ms=15000,
    )


def _make_mock_providers(
    tmp_path: Path, segments: list[Segment] | None = None
) -> tuple[AsyncMock, AsyncMock, AsyncMock, AsyncMock]:
    """Create mock providers for all pipeline interfaces."""
    if segments is None:
        segments = _make_segments()

    transcriber = AsyncMock()
    transcriber.transcribe = AsyncMock(
        return_value=_make_transcription_result(segments)
    )
    transcriber.estimate_cost = MagicMock(return_value=0.50)

    translator = AsyncMock()

    async def _mock_translate(segment, context_before, context_after, glossary=None):
        return Segment(
            id=segment.id,
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            text=f"Translated: {segment.text}",
            speaker=segment.speaker,
            confidence=segment.confidence,
        )

    translator.translate = AsyncMock(side_effect=_mock_translate)
    translator.estimate_cost = MagicMock(return_value=0.30)

    synthesizer = AsyncMock()

    async def _mock_synthesize(segment, voice, output_path):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"fake audio data")
        return output_path

    synthesizer.synthesize = AsyncMock(side_effect=_mock_synthesize)
    synthesizer.estimate_cost = MagicMock(return_value=0.80)

    separator = AsyncMock()
    voice_path = tmp_path / "voice.wav"
    bg_path = tmp_path / "background.wav"
    voice_path.write_bytes(b"voice data")
    bg_path.write_bytes(b"background data")
    separator.separate = AsyncMock(
        return_value=SeparationResult(
            voice_path=voice_path,
            background_path=bg_path,
            warnings=[],
        )
    )
    separator.estimate_cost = MagicMock(return_value=0.0)

    return transcriber, translator, synthesizer, separator


# --- Tests ---


class TestPipelineOptions:
    """Tests for PipelineOptions dataclass."""

    def test_defaults(self):
        opts = PipelineOptions()
        assert opts.voice == "masculina"
        assert opts.subtitles_only is False
        assert opts.debug is False
        assert opts.keep_temp is False

    def test_custom_values(self):
        opts = PipelineOptions(
            voice="feminina", subtitles_only=True, debug=True, keep_temp=True
        )
        assert opts.voice == "feminina"
        assert opts.subtitles_only is True
        assert opts.debug is True
        assert opts.keep_temp is True


class TestPipelineError:
    """Tests for PipelineError."""

    def test_attributes(self):
        err = PipelineError(
            message="Something failed",
            step="transcription",
            remediation="Check API key",
        )
        assert err.message == "Something failed"
        assert err.step == "transcription"
        assert err.remediation == "Check API key"
        assert str(err) == "Something failed"


class TestTempDirectoryManagement:
    """Tests for temp directory setup and cleanup."""

    def test_setup_creates_subdirectories(self, tmp_path):
        config = _make_config()
        options = PipelineOptions()
        transcriber, translator, synthesizer, separator = _make_mock_providers(tmp_path)

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )
        pipeline._temp_dir = tmp_path / "test_temp"
        pipeline._setup_temp_dir()

        expected_subdirs = [
            "audio", "transcription", "translation",
            "synthesis", "subtitles", "video", "sync",
        ]
        for subdir in expected_subdirs:
            assert (tmp_path / "test_temp" / subdir).exists()

    def test_setup_removes_existing_dir(self, tmp_path):
        config = _make_config()
        options = PipelineOptions()
        transcriber, translator, synthesizer, separator = _make_mock_providers(tmp_path)

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )
        # Create existing temp dir with content
        temp_dir = tmp_path / "test_temp"
        temp_dir.mkdir()
        (temp_dir / "old_file.txt").write_text("old content")

        pipeline._temp_dir = temp_dir
        pipeline._setup_temp_dir()

        assert not (temp_dir / "old_file.txt").exists()
        assert (temp_dir / "audio").exists()

    def test_cleanup_removes_temp_dir(self, tmp_path):
        config = _make_config()
        options = PipelineOptions()
        transcriber, translator, synthesizer, separator = _make_mock_providers(tmp_path)

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )
        temp_dir = tmp_path / "test_temp"
        temp_dir.mkdir()
        (temp_dir / "file.txt").write_text("data")
        pipeline._temp_dir = temp_dir

        pipeline._cleanup_temp_dir()
        assert not temp_dir.exists()


class TestCheckpointManagement:
    """Tests for checkpoint persistence and resume logic."""

    def test_persist_checkpoint_saves_file(self, tmp_path):
        config = _make_config()
        options = PipelineOptions()
        transcriber, translator, synthesizer, separator = _make_mock_providers(tmp_path)

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )
        pipeline._checkpoint_path = tmp_path / "test.checkpoint"
        pipeline._checkpoint = PipelineCheckpoint(
            input_file="/some/video.mp4",
            started_at=__import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ),
            last_completed_step=PipelineStep.EXTRACTION,
            steps={},
        )

        pipeline._persist_checkpoint(
            PipelineStep.EXTRACTION,
            ["/tmp/audio.wav"],
            duration=5.0,
            cost=0.0,
        )

        assert pipeline._checkpoint_path.exists()
        data = json.loads(pipeline._checkpoint_path.read_text())
        assert data["last_completed_step"] == "extraction"
        assert "extraction" in data["steps"]
        assert data["steps"]["extraction"]["output_files"] == ["/tmp/audio.wav"]

    def test_completed_steps_returns_set(self, tmp_path):
        config = _make_config()
        options = PipelineOptions()
        transcriber, translator, synthesizer, separator = _make_mock_providers(tmp_path)

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )
        # No checkpoint
        pipeline._checkpoint = None
        assert pipeline._completed_steps() == set()

        # With checkpoint having steps
        from datetime import datetime, timezone

        pipeline._checkpoint = PipelineCheckpoint(
            input_file="video.mp4",
            started_at=datetime.now(timezone.utc),
            last_completed_step=PipelineStep.TRANSCRIPTION,
            steps={
                PipelineStep.EXTRACTION: StepCheckpoint(
                    step=PipelineStep.EXTRACTION,
                    completed_at=datetime.now(timezone.utc),
                    output_files=[],
                    duration_seconds=1.0,
                    cost_brl=0.0,
                ),
                PipelineStep.TRANSCRIPTION: StepCheckpoint(
                    step=PipelineStep.TRANSCRIPTION,
                    completed_at=datetime.now(timezone.utc),
                    output_files=[],
                    duration_seconds=2.0,
                    cost_brl=0.5,
                ),
            },
        )
        completed = pipeline._completed_steps()
        assert PipelineStep.EXTRACTION in completed
        assert PipelineStep.TRANSCRIPTION in completed
        assert PipelineStep.TRANSLATION not in completed


class TestDataPersistence:
    """Tests for transcription and segment save/load helpers."""

    def test_save_and_load_transcription(self, tmp_path):
        config = _make_config()
        options = PipelineOptions()
        transcriber, translator, synthesizer, separator = _make_mock_providers(tmp_path)

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )

        segments = _make_segments(2)
        transcription = _make_transcription_result(segments)
        path = tmp_path / "transcription.json"

        pipeline._save_transcription(transcription, path)
        loaded = pipeline._load_transcription(path)

        assert loaded.source_language == "en"
        assert loaded.total_duration_ms == 15000
        assert len(loaded.segments) == 2
        assert loaded.segments[0].id == "seg_000"
        assert loaded.segments[0].text == segments[0].text

    def test_save_and_load_segments(self, tmp_path):
        config = _make_config()
        options = PipelineOptions()
        transcriber, translator, synthesizer, separator = _make_mock_providers(tmp_path)

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )

        segments = _make_segments(3)
        path = tmp_path / "segments.json"

        pipeline._save_segments(segments, path)
        loaded = pipeline._load_segments(path)

        assert len(loaded) == 3
        for orig, loaded_seg in zip(segments, loaded):
            assert orig.id == loaded_seg.id
            assert orig.start_ms == loaded_seg.start_ms
            assert orig.end_ms == loaded_seg.end_ms
            assert orig.text == loaded_seg.text


class TestSubtitlesOnlyMode:
    """Tests for the subtitles-only pipeline mode."""

    @pytest.mark.asyncio
    async def test_subtitles_only_skips_synthesis_and_assembly(self, tmp_path):
        """Subtitles-only mode should not call synthesizer or separator."""
        config = _make_config()
        options = PipelineOptions(subtitles_only=True)
        segments = _make_segments(2)
        transcriber, translator, synthesizer, separator = _make_mock_providers(
            tmp_path, segments
        )

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )

        # Create a fake input video
        input_path = tmp_path / "input_video.mp4"
        input_path.write_bytes(b"fake video")
        output_dir = tmp_path / "output"

        # Mock extract_audio to avoid FFmpeg dependency
        with patch("dubbing.pipeline.extract_audio") as mock_extract:
            audio_out = tmp_path / "audio.wav"
            audio_out.write_bytes(b"fake audio")
            mock_extract.return_value = audio_out

            with patch("dubbing.pipeline.generate_srt") as mock_srt:
                srt_out = output_dir / "input_video_pt-BR.srt"
                srt_out.parent.mkdir(parents=True, exist_ok=True)
                srt_out.write_text("1\n00:00:00,000 --> 00:00:05,000\nTest\n")
                mock_srt.return_value = srt_out

                result = await pipeline.run(input_path, output_dir)

        # Synthesis and separation should NOT have been called
        synthesizer.synthesize.assert_not_called()
        separator.separate.assert_not_called()

        # Transcription and translation should have been called
        transcriber.transcribe.assert_called_once()
        assert translator.translate.call_count == 2

        assert result.output_path == srt_out


class TestPartialFailureHandling:
    """Tests for handling partial synthesis failures."""

    @pytest.mark.asyncio
    async def test_synthesis_partial_failure_logs_failed_segments(self, tmp_path):
        """When some segments fail synthesis, pipeline continues and reports them."""
        config = _make_config()
        options = PipelineOptions()
        segments = _make_segments(3)
        transcriber, translator, synthesizer, separator = _make_mock_providers(
            tmp_path, segments
        )

        # Make the second segment's synthesis fail
        call_count = [0]

        async def _failing_synthesize(segment, voice, output_path):
            call_count[0] += 1
            if segment.id == "seg_001":
                raise RuntimeError("API timeout")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"audio data")
            return output_path

        synthesizer.synthesize = AsyncMock(side_effect=_failing_synthesize)

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )

        # Test the _synthesize method directly
        pipeline._temp_dir = tmp_path / "temp"
        pipeline._temp_dir.mkdir()
        pipeline._checkpoint_path = tmp_path / "test.checkpoint"
        pipeline._checkpoint = PipelineCheckpoint(
            input_file="test.mp4",
            started_at=__import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ),
            last_completed_step=PipelineStep.EXTRACTION,
            steps={},
        )

        translated = [
            Segment(id=f"seg_{i:03d}", start_ms=i * 5000, end_ms=(i + 1) * 5000 - 500, text=f"Text {i}")
            for i in range(3)
        ]

        synthesis_dir = tmp_path / "temp" / "synthesis"
        results = await pipeline._synthesize(translated, synthesis_dir, "test")

        # Should have 2 successful segments (seg_000 and seg_002)
        assert len(results) == 2
        # Failed segment should be recorded
        assert len(pipeline._failed_segments) == 1
        assert "seg_001" in pipeline._failed_segments[0]


class TestPipelineRemediation:
    """Tests for error remediation messages."""

    def test_api_key_error(self):
        from dubbing.pipeline import _get_remediation

        err = Exception("Authentication failed: invalid api_key")
        assert "API key" in _get_remediation(err)

    def test_timeout_error(self):
        from dubbing.pipeline import _get_remediation

        err = Exception("Request timed out after 30s")
        assert "connection" in _get_remediation(err).lower() or "timeout" in _get_remediation(err).lower()

    def test_disk_space_error(self):
        from dubbing.pipeline import _get_remediation

        err = OSError("No space left on device")
        assert "disk" in _get_remediation(err).lower() or "space" in _get_remediation(err).lower()

    def test_ffmpeg_error(self):
        from dubbing.pipeline import _get_remediation

        err = Exception("ffmpeg: command not found")
        assert "FFmpeg" in _get_remediation(err)

    def test_generic_error(self):
        from dubbing.pipeline import _get_remediation

        err = Exception("Something unexpected happened")
        remediation = _get_remediation(err)
        assert len(remediation) > 0


class TestFullPipelineRun:
    """Integration-style tests for full pipeline execution with mocked providers."""

    @pytest.mark.asyncio
    async def test_full_pipeline_executes_all_steps(self, tmp_path):
        """Full pipeline should call all providers in order."""
        config = _make_config()
        options = PipelineOptions()
        segments = _make_segments(2)
        transcriber, translator, synthesizer, separator = _make_mock_providers(
            tmp_path, segments
        )

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )

        input_path = tmp_path / "input_video.mp4"
        input_path.write_bytes(b"fake video")
        output_dir = tmp_path / "output"

        with patch("dubbing.pipeline.extract_audio") as mock_extract:
            audio_out = tmp_path / "audio.wav"
            audio_out.write_bytes(b"fake audio")
            mock_extract.return_value = audio_out

            with patch("dubbing.pipeline.generate_srt") as mock_srt:
                srt_out = tmp_path / "subs.srt"
                srt_out.write_text("1\n00:00:00,000 --> 00:00:05,000\nTest\n")
                mock_srt.return_value = srt_out

                with patch("dubbing.pipeline.assemble_video") as mock_assemble:
                    from dubbing.engines.assembler import AssemblyResult

                    out_video = output_dir / "input_video_pt-BR.mp4"
                    out_video.parent.mkdir(parents=True, exist_ok=True)
                    out_video.write_bytes(b"final video")
                    mock_assemble.return_value = AssemblyResult(
                        output_path=out_video,
                        video_duration_ms=15000.0,
                        audio_duration_ms=14800.0,
                        drift_ms=200.0,
                    )

                    result = await pipeline.run(input_path, output_dir)

        # All providers should have been called
        mock_extract.assert_called_once()
        transcriber.transcribe.assert_called_once()
        separator.separate.assert_called_once()
        assert translator.translate.call_count == 2  # 2 segments
        assert synthesizer.synthesize.call_count == 2
        mock_srt.assert_called_once()
        mock_assemble.assert_called_once()

        assert isinstance(result, PipelineResult)
        assert result.output_path == out_video

    @pytest.mark.asyncio
    async def test_keep_temp_preserves_files(self, tmp_path):
        """When --manter-temp is set, temp files should be preserved."""
        config = _make_config()
        options = PipelineOptions(keep_temp=True, subtitles_only=True)
        segments = _make_segments(1)
        transcriber, translator, synthesizer, separator = _make_mock_providers(
            tmp_path, segments
        )

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )

        input_path = tmp_path / "video.mp4"
        input_path.write_bytes(b"fake video")
        output_dir = tmp_path / "output"

        with patch("dubbing.pipeline.extract_audio") as mock_extract:
            audio_out = tmp_path / "audio.wav"
            audio_out.write_bytes(b"fake audio")
            mock_extract.return_value = audio_out

            with patch("dubbing.pipeline.generate_srt") as mock_srt:
                srt_out = output_dir / "video_pt-BR.srt"
                srt_out.parent.mkdir(parents=True, exist_ok=True)
                srt_out.write_text("1\n00:00:00,000 --> 00:00:01,000\nTest\n")
                mock_srt.return_value = srt_out

                await pipeline.run(input_path, output_dir)

        # Temp directory should still exist
        temp_dir = output_dir / "video_temp"
        assert temp_dir.exists()

    @pytest.mark.asyncio
    async def test_temp_cleaned_on_success_without_keep_temp(self, tmp_path):
        """Without --manter-temp, temp files should be cleaned on success."""
        config = _make_config()
        options = PipelineOptions(keep_temp=False, subtitles_only=True)
        segments = _make_segments(1)
        transcriber, translator, synthesizer, separator = _make_mock_providers(
            tmp_path, segments
        )

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )

        input_path = tmp_path / "video.mp4"
        input_path.write_bytes(b"fake video")
        output_dir = tmp_path / "output"

        with patch("dubbing.pipeline.extract_audio") as mock_extract:
            audio_out = tmp_path / "audio.wav"
            audio_out.write_bytes(b"fake audio")
            mock_extract.return_value = audio_out

            with patch("dubbing.pipeline.generate_srt") as mock_srt:
                srt_out = output_dir / "video_pt-BR.srt"
                srt_out.parent.mkdir(parents=True, exist_ok=True)
                srt_out.write_text("1\n00:00:00,000 --> 00:00:01,000\nTest\n")
                mock_srt.return_value = srt_out

                await pipeline.run(input_path, output_dir)

        # Temp directory should NOT exist
        temp_dir = output_dir / "video_temp"
        assert not temp_dir.exists()


class TestCheckpointResume:
    """Tests for checkpoint resume functionality."""

    @pytest.mark.asyncio
    async def test_resume_skips_completed_steps(self, tmp_path):
        """When a valid checkpoint exists, completed steps should be skipped."""
        from datetime import datetime, timezone

        config = _make_config()
        options = PipelineOptions(subtitles_only=True)
        segments = _make_segments(2)
        transcriber, translator, synthesizer, separator = _make_mock_providers(
            tmp_path, segments
        )

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )

        input_path = tmp_path / "video.mp4"
        input_path.write_bytes(b"fake video")
        output_dir = tmp_path / "output"
        output_dir.mkdir(parents=True)

        # Create a fake audio file that extraction would have produced
        audio_file = output_dir / "video_temp" / "audio" / "video_audio.wav"
        audio_file.parent.mkdir(parents=True, exist_ok=True)
        audio_file.write_bytes(b"fake audio data")

        # Create a checkpoint with extraction already done
        checkpoint = PipelineCheckpoint(
            input_file=str(input_path),
            started_at=datetime.now(timezone.utc),
            last_completed_step=PipelineStep.EXTRACTION,
            steps={
                PipelineStep.EXTRACTION: StepCheckpoint(
                    step=PipelineStep.EXTRACTION,
                    completed_at=datetime.now(timezone.utc),
                    output_files=[str(audio_file)],
                    duration_seconds=2.0,
                    cost_brl=0.0,
                ),
            },
        )
        checkpoint_path = output_dir / "video.checkpoint"
        save_checkpoint(checkpoint, checkpoint_path)

        with patch("dubbing.pipeline.extract_audio") as mock_extract:
            with patch("dubbing.pipeline.generate_srt") as mock_srt:
                srt_out = output_dir / "video_pt-BR.srt"
                srt_out.write_text("1\n00:00:00,000 --> 00:00:05,000\nTest\n")
                mock_srt.return_value = srt_out

                await pipeline.run(input_path, output_dir)

        # Extraction should NOT have been called (resumed from checkpoint)
        mock_extract.assert_not_called()
        # But transcription should have been called
        transcriber.transcribe.assert_called_once()


class TestPipelineFailure:
    """Tests for pipeline failure behavior."""

    @pytest.mark.asyncio
    async def test_failure_preserves_temp_files(self, tmp_path):
        """On failure, temp files should be preserved."""
        config = _make_config()
        options = PipelineOptions(subtitles_only=True)
        segments = _make_segments(2)
        transcriber, translator, synthesizer, separator = _make_mock_providers(
            tmp_path, segments
        )

        # Make transcription fail
        transcriber.transcribe = AsyncMock(
            side_effect=RuntimeError("API crashed")
        )

        pipeline = DubbingPipeline(
            config=config,
            options=options,
            transcriber=transcriber,
            translator=translator,
            synthesizer=synthesizer,
            separator=separator,
        )

        input_path = tmp_path / "video.mp4"
        input_path.write_bytes(b"fake video")
        output_dir = tmp_path / "output"

        with patch("dubbing.pipeline.extract_audio") as mock_extract:
            audio_out = tmp_path / "audio.wav"
            audio_out.write_bytes(b"fake audio")
            mock_extract.return_value = audio_out

            with pytest.raises(PipelineError) as exc_info:
                await pipeline.run(input_path, output_dir)

        # Temp directory should still exist
        temp_dir = output_dir / "video_temp"
        assert temp_dir.exists()

        # Error should include remediation
        assert exc_info.value.step == "transcription"
        assert len(exc_info.value.remediation) > 0

"""Pipeline orchestrator for the dubbing workflow.

Orchestrates the full dubbing pipeline: extract → separate (parallel with
transcribe) → translate → synthesize → sync → subtitles → assemble.

Requirements: 9.1, 9.2, 9.3, 9.4, 12.1, 12.2, 12.3, 12.4, 12.5, 12.6,
              13.3, 13.4, 13.5, 13.6, 13.7
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dubbing.checkpoint import (
    PipelineCheckpoint,
    StepCheckpoint,
    load_checkpoint,
    save_checkpoint,
    validate_checkpoint,
)
from dubbing.config import FullPipelineConfig
from dubbing.cost import CostEstimator
from dubbing.engines.assembler import assemble_video
from dubbing.engines.extractor import extract_audio
from dubbing.engines.subtitle import generate_srt
from dubbing.engines.sync import SyncEngine, SyncResult
from dubbing.interfaces.separator import AudioSeparator, SeparationResult
from dubbing.interfaces.synthesizer import VoiceSynthesizer
from dubbing.interfaces.transcriber import TranscriptionEngine
from dubbing.interfaces.translator import TranslationEngine
from dubbing.models.cost_report import CostReport
from dubbing.models.pipeline_state import PipelineStep
from dubbing.models.segment import Segment, SynthesizedSegment, TranscriptionResult

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """Raised when a non-recoverable pipeline error occurs.

    Attributes:
        message: Human-readable error description.
        step: The pipeline step that failed.
        remediation: Actionable suggestion for the user.
    """

    def __init__(self, message: str, step: str = "", remediation: str = ""):
        self.message = message
        self.step = step
        self.remediation = remediation
        super().__init__(message)


@dataclass
class PipelineOptions:
    """Options controlling pipeline behavior."""

    voice: str = "masculina"
    subtitles_only: bool = False
    debug: bool = False
    keep_temp: bool = False


@dataclass
class PipelineResult:
    """Result of a completed pipeline run."""

    output_path: Path
    cost_report: CostReport
    failed_segments: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class DubbingPipeline:
    """Main pipeline orchestrator.

    Coordinates the full dubbing workflow with parallel execution,
    checkpoint persistence, temp file management, and error handling.
    """

    def __init__(
        self,
        config: FullPipelineConfig,
        options: PipelineOptions,
        transcriber: TranscriptionEngine,
        translator: TranslationEngine,
        synthesizer: VoiceSynthesizer,
        separator: AudioSeparator,
    ) -> None:
        self.config = config
        self.options = options
        self.transcriber = transcriber
        self.translator = translator
        self.synthesizer = synthesizer
        self.separator = separator
        self.cost_estimator = CostEstimator(config.costs)
        self.sync_engine = SyncEngine()

        self._temp_dir: Path | None = None
        self._checkpoint_path: Path | None = None
        self._checkpoint: PipelineCheckpoint | None = None
        self._failed_segments: list[str] = []
        self._warnings: list[str] = []
        self._step_costs: dict[PipelineStep, float] = {}

    async def run(self, input_path: Path, output_dir: Path) -> PipelineResult:
        """Execute the dubbing pipeline.

        Args:
            input_path: Path to the input video file.
            output_dir: Directory for output files.

        Returns:
            PipelineResult with output path, cost report, and warnings.

        Raises:
            PipelineError: On non-recoverable errors.
        """
        basename = input_path.stem
        output_dir.mkdir(parents=True, exist_ok=True)

        # Setup checkpoint first (before temp dir, since resume needs existing files)
        self._temp_dir = output_dir / f"{basename}_temp"
        self._checkpoint_path = output_dir / f"{basename}.checkpoint"
        resume_step = await self._handle_checkpoint_resume(input_path)

        # Setup temp directory (skip full reset if resuming)
        if resume_step is not None:
            self._ensure_temp_subdirs()
        else:
            self._setup_temp_dir()

        # Initialize checkpoint if not resuming
        if self._checkpoint is None:
            self._checkpoint = PipelineCheckpoint(
                input_file=str(input_path),
                started_at=datetime.now(timezone.utc),
                last_completed_step=PipelineStep.EXTRACTION,
                steps={},
                config_hash="",
            )

        try:
            if self.options.subtitles_only:
                result = await self._run_subtitles_only(
                    input_path, output_dir, basename, resume_step
                )
            else:
                result = await self._run_full_pipeline(
                    input_path, output_dir, basename, resume_step
                )

            # Clean up temp files on success (unless --manter-temp)
            if not self.options.keep_temp:
                self._cleanup_temp_dir()

            return result

        except Exception as e:
            # Preserve temp files on failure
            self._warnings.append(
                f"Pipeline failed. Temporary files preserved at: {self._temp_dir}"
            )
            logger.error(
                "Pipeline failed. Temp files at: %s", self._temp_dir
            )
            if isinstance(e, PipelineError):
                raise
            raise PipelineError(
                message=str(e),
                step="pipeline",
                remediation=_get_remediation(e),
            ) from e

    async def _run_subtitles_only(
        self,
        input_path: Path,
        output_dir: Path,
        basename: str,
        resume_step: PipelineStep | None,
    ) -> PipelineResult:
        """Execute subtitles-only mode: extract → transcribe → translate → subtitles.

        Skips synthesis, separation, sync, and assembly entirely.
        """
        steps_done = self._completed_steps()

        # Step 1: Extract audio
        audio_path = self._temp_dir / "audio" / f"{basename}_audio.wav"
        if PipelineStep.EXTRACTION not in steps_done:
            audio_path = await self._extract(input_path, audio_path)
        else:
            logger.info("Skipping extraction (resumed from checkpoint)")

        # Step 2: Transcribe
        transcription_path = self._temp_dir / "transcription" / f"{basename}_transcription.json"
        if PipelineStep.TRANSCRIPTION not in steps_done:
            transcription = await self._transcribe(audio_path)
            self._save_transcription(transcription, transcription_path)
        else:
            logger.info("Skipping transcription (resumed from checkpoint)")
            transcription = self._load_transcription(transcription_path)

        # Step 3: Translate
        translation_path = self._temp_dir / "translation" / f"{basename}_translation.json"
        if PipelineStep.TRANSLATION not in steps_done:
            translated_segments = await self._translate(transcription.segments)
            self._save_segments(translated_segments, translation_path)
        else:
            logger.info("Skipping translation (resumed from checkpoint)")
            translated_segments = self._load_segments(translation_path)

        # Step 4: Generate subtitles
        srt_path = output_dir / f"{basename}_pt-BR.srt"
        if PipelineStep.SUBTITLES not in steps_done:
            srt_path = self._generate_subtitles(translated_segments, srt_path)

        # Build cost report (subtitles-only: only transcription + translation)
        cost_report = self.cost_estimator.estimate(
            audio_duration_seconds=transcription.total_duration_ms / 1000.0,
            estimated_char_count=sum(len(s.text) for s in translated_segments),
            mode="subtitles-only",
        )
        cost_report.total_actual_brl = sum(self._step_costs.values())

        return PipelineResult(
            output_path=srt_path,
            cost_report=cost_report,
            failed_segments=self._failed_segments,
            warnings=self._warnings,
        )

    async def _run_full_pipeline(
        self,
        input_path: Path,
        output_dir: Path,
        basename: str,
        resume_step: PipelineStep | None,
    ) -> PipelineResult:
        """Execute the full dubbing pipeline with all steps."""
        steps_done = self._completed_steps()

        # Step 1: Extract audio
        audio_path = self._temp_dir / "audio" / f"{basename}_audio.wav"
        if PipelineStep.EXTRACTION not in steps_done:
            audio_path = await self._extract(input_path, audio_path)
        else:
            logger.info("Skipping extraction (resumed from checkpoint)")

        # Steps 2 & 3: Transcribe and Separate in parallel
        transcription_path = (
            self._temp_dir / "transcription" / f"{basename}_transcription.json"
        )
        background_path = self._temp_dir / "audio" / f"{basename}_background.wav"

        transcription: TranscriptionResult | None = None
        separation_result: SeparationResult | None = None

        need_transcription = PipelineStep.TRANSCRIPTION not in steps_done
        need_separation = PipelineStep.SEPARATION not in steps_done

        if need_transcription and need_separation:
            # Run both in parallel
            transcription, separation_result = await self._parallel_transcribe_separate(
                audio_path, transcription_path, basename
            )
        elif need_transcription:
            transcription = await self._transcribe(audio_path)
            self._save_transcription(transcription, transcription_path)
        elif need_separation:
            separation_result = await self._separate(
                audio_path, self._temp_dir / "audio"
            )

        # Load from checkpoint if skipped
        if transcription is None:
            logger.info("Skipping transcription (resumed from checkpoint)")
            transcription = self._load_transcription(transcription_path)
        if separation_result is None and PipelineStep.SEPARATION in steps_done:
            logger.info("Skipping separation (resumed from checkpoint)")
            separation_result = SeparationResult(
                voice_path=self._temp_dir / "audio" / f"{basename}_voice.wav",
                background_path=background_path,
                warnings=[],
            )

        # Step 4: Translate
        translation_path = (
            self._temp_dir / "translation" / f"{basename}_translation.json"
        )
        if PipelineStep.TRANSLATION not in steps_done:
            translated_segments = await self._translate(transcription.segments)
            self._save_segments(translated_segments, translation_path)
        else:
            logger.info("Skipping translation (resumed from checkpoint)")
            translated_segments = self._load_segments(translation_path)

        # Step 5: Synthesize with bounded concurrency
        synthesis_dir = self._temp_dir / "synthesis"
        if PipelineStep.SYNTHESIS not in steps_done:
            synthesized_segments = await self._synthesize(
                translated_segments, synthesis_dir, basename
            )
        else:
            logger.info("Skipping synthesis (resumed from checkpoint)")
            synthesized_segments = self._load_synthesized_segments(
                translated_segments, synthesis_dir, basename
            )

        # Step 6: Synchronize
        sync_dir = self._temp_dir / "sync"
        if PipelineStep.SYNC not in steps_done:
            sync_results = self._sync(
                transcription.segments, synthesized_segments, sync_dir, basename
            )
            # Build the synced voice audio WAV from sync results
            self._build_synced_audio(
                sync_results=sync_results,
                synthesized_segments=synthesized_segments,
                total_duration_ms=transcription.total_duration_ms,
                output_path=self._build_synced_audio_path(sync_dir, basename),
            )
        else:
            logger.info("Skipping sync (resumed from checkpoint)")
            sync_results = []  # Will be read from file if needed

        # Step 7: Generate subtitles
        srt_path = self._temp_dir / "subtitles" / f"{basename}_pt-BR.srt"
        if PipelineStep.SUBTITLES not in steps_done:
            srt_path = self._generate_subtitles(translated_segments, srt_path)
        else:
            logger.info("Skipping subtitles (resumed from checkpoint)")

        # Guard: ensure we have synthesized segments before assembly
        if not synthesized_segments:
            raise PipelineError(
                message="No speech segments detected in the input audio. "
                        "The video may not contain spoken content, or the audio "
                        "may be too quiet for transcription.",
                step="assembly",
                remediation="Verify the input video contains audible speech. "
                            "Try playing the extracted audio file at: "
                            f"{self._temp_dir / 'audio'}",
            )

        # Step 8: Assemble final video
        output_path = output_dir / f"{basename}_pt-BR.mp4"
        if PipelineStep.ASSEMBLY not in steps_done:
            output_path = await self._assemble(
                input_path=input_path,
                voice_audio=self._build_synced_audio_path(sync_dir, basename),
                background_audio=separation_result.background_path,
                srt_path=srt_path,
                output_path=output_path,
            )

        # Build cost report
        cost_report = self.cost_estimator.estimate(
            audio_duration_seconds=transcription.total_duration_ms / 1000.0,
            estimated_char_count=sum(len(s.text) for s in translated_segments),
            mode="full",
        )
        cost_report.total_actual_brl = sum(self._step_costs.values())
        cost_report.check_discrepancy()

        return PipelineResult(
            output_path=output_path,
            cost_report=cost_report,
            failed_segments=self._failed_segments,
            warnings=self._warnings + cost_report.warnings,
        )

    # --- Individual Step Methods ---

    async def _extract(self, input_path: Path, output_path: Path) -> Path:
        """Extract audio from video file."""
        logger.info("Step: extraction — extracting audio from %s", input_path.name)
        start = time.time()

        try:
            result = await extract_audio(input_path, output_path)
        except Exception as e:
            raise PipelineError(
                message=f"Audio extraction failed: {e}",
                step="extraction",
                remediation="Check that the input file is a valid video with an audio track.",
            ) from e

        duration = time.time() - start
        self._persist_checkpoint(
            PipelineStep.EXTRACTION, [str(result)], duration, cost=0.0
        )
        return result

    async def _transcribe(self, audio_path: Path) -> TranscriptionResult:
        """Transcribe audio to text segments."""
        logger.info("Step: transcription — transcribing audio")
        start = time.time()

        try:
            result = await self.transcriber.transcribe(audio_path)
        except Exception as e:
            raise PipelineError(
                message=f"Transcription failed: {e}",
                step="transcription",
                remediation="Check API key validity and network connection.",
            ) from e

        duration = time.time() - start
        cost = self.transcriber.estimate_cost(result.total_duration_ms / 1000.0)
        self._step_costs[PipelineStep.TRANSCRIPTION] = cost
        self._persist_checkpoint(
            PipelineStep.TRANSCRIPTION, [], duration, cost=cost
        )
        return result

    async def _separate(
        self, audio_path: Path, output_dir: Path
    ) -> SeparationResult:
        """Separate voice from background audio."""
        logger.info("Step: separation — separating voice and background")
        start = time.time()

        try:
            result = await self.separator.separate(audio_path, output_dir)
        except Exception as e:
            raise PipelineError(
                message=f"Audio separation failed: {e}",
                step="separation",
                remediation="Ensure Demucs is installed and audio file is valid.",
            ) from e

        duration = time.time() - start
        output_files = [str(result.voice_path), str(result.background_path)]
        self._persist_checkpoint(
            PipelineStep.SEPARATION, output_files, duration, cost=0.0
        )
        if result.warnings:
            self._warnings.extend(result.warnings)
        return result

    async def _translate(self, segments: list[Segment]) -> list[Segment]:
        """Translate all segments from English to pt-BR."""
        logger.info("Step: translation — translating %d segments", len(segments))
        start = time.time()

        translated: list[Segment] = []
        glossary: dict[str, str] = {}

        for i, segment in enumerate(segments):
            context_before = segments[max(0, i - 3):i]
            context_after = segments[i + 1:i + 4]

            try:
                translated_seg = await self.translator.translate(
                    segment=segment,
                    context_before=context_before,
                    context_after=context_after,
                    glossary=glossary,
                )
                translated.append(translated_seg)
            except Exception as e:
                logger.error(
                    "Translation failed for segment %s: %s", segment.id, e
                )
                # Use original text as fallback
                translated.append(segment)
                self._warnings.append(
                    f"Segment {segment.id}: translation failed, using original text"
                )

        duration = time.time() - start
        total_chars = sum(len(s.text) for s in segments)
        cost = self.translator.estimate_cost(total_chars)
        self._step_costs[PipelineStep.TRANSLATION] = cost
        self._persist_checkpoint(
            PipelineStep.TRANSLATION, [], duration, cost=cost
        )
        return translated

    async def _synthesize(
        self,
        segments: list[Segment],
        output_dir: Path,
        basename: str,
    ) -> list[SynthesizedSegment]:
        """Synthesize speech for all segments with bounded concurrency."""
        logger.info("Step: synthesis — synthesizing %d segments", len(segments))
        start = time.time()
        output_dir.mkdir(parents=True, exist_ok=True)

        max_workers = self.config.pipeline.parallel_synthesis_workers
        semaphore = asyncio.Semaphore(max_workers)
        results: list[SynthesizedSegment | None] = [None] * len(segments)

        async def _synth_one(idx: int, segment: Segment) -> None:
            async with semaphore:
                output_path = output_dir / f"{basename}_seg_{idx:03d}.mp3"
                try:
                    audio_path = await self.synthesizer.synthesize(
                        segment=segment,
                        voice=self.options.voice,
                        output_path=output_path,
                    )
                    # Create SynthesizedSegment (use default values for metadata)
                    results[idx] = SynthesizedSegment(
                        segment=segment,
                        audio_path=audio_path,
                        audio_duration_ms=segment.duration_ms,  # placeholder
                        sample_rate=44100,
                        bit_depth=16,
                    )
                except Exception as e:
                    logger.error(
                        "Synthesis failed for segment %s: %s", segment.id, e
                    )
                    self._failed_segments.append(
                        f"{segment.id}: synthesis error — {e}"
                    )

        tasks = [_synth_one(i, seg) for i, seg in enumerate(segments)]
        await asyncio.gather(*tasks)

        # Filter out failed segments (None entries)
        synthesized = [r for r in results if r is not None]

        duration = time.time() - start
        total_chars = sum(len(s.text) for s in segments)
        cost = self.synthesizer.estimate_cost(total_chars)
        self._step_costs[PipelineStep.SYNTHESIS] = cost
        output_files = [str(s.audio_path) for s in synthesized]
        self._persist_checkpoint(
            PipelineStep.SYNTHESIS, output_files, duration, cost=cost
        )

        if self._failed_segments:
            logger.warning(
                "%d segments failed synthesis", len(self._failed_segments)
            )

        return synthesized

    def _sync(
        self,
        original_segments: list[Segment],
        synthesized_segments: list[SynthesizedSegment],
        output_dir: Path,
        basename: str,
    ) -> list[SyncResult]:
        """Synchronize synthesized speech with original timing."""
        logger.info("Step: sync — synchronizing %d segments", len(synthesized_segments))
        start = time.time()
        output_dir.mkdir(parents=True, exist_ok=True)

        # Match original segments to synthesized ones (handle partial failures)
        matched_originals = []
        for synth in synthesized_segments:
            for orig in original_segments:
                if orig.id == synth.segment.id:
                    matched_originals.append(orig)
                    break

        try:
            sync_results = self.sync_engine.synchronize(
                original_segments=matched_originals,
                synthesized_segments=synthesized_segments,
                translator=self.translator,
            )
        except Exception as e:
            raise PipelineError(
                message=f"Synchronization failed: {e}",
                step="sync",
                remediation="Check that synthesized segments match original segments.",
            ) from e

        duration = time.time() - start
        self._persist_checkpoint(
            PipelineStep.SYNC, [], duration, cost=0.0
        )

        # Collect sync warnings
        for result in sync_results:
            self._warnings.extend(result.warnings)

        return sync_results

    def _generate_subtitles(
        self, segments: list[Segment], output_path: Path
    ) -> Path:
        """Generate SRT subtitle file from translated segments."""
        logger.info("Step: subtitles — generating SRT file")
        start = time.time()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            result = generate_srt(segments, output_path)
        except Exception as e:
            raise PipelineError(
                message=f"Subtitle generation failed: {e}",
                step="subtitles",
                remediation="Check that translated segments have valid text and timestamps.",
            ) from e

        duration = time.time() - start
        self._persist_checkpoint(
            PipelineStep.SUBTITLES, [str(result)], duration, cost=0.0
        )
        return result

    async def _assemble(
        self,
        input_path: Path,
        voice_audio: Path,
        background_audio: Path,
        srt_path: Path,
        output_path: Path,
    ) -> Path:
        """Assemble the final dubbed video."""
        logger.info("Step: assembly — assembling final video")
        start = time.time()

        srt = srt_path if self.config.assembly.embed_subtitles else None

        try:
            result = await assemble_video(
                input_video=input_path,
                voice_audio=voice_audio,
                background_audio=background_audio,
                output_path=output_path,
                srt_path=srt,
            )
        except Exception as e:
            raise PipelineError(
                message=f"Video assembly failed: {e}",
                step="assembly",
                remediation="Check FFmpeg installation and disk space.",
            ) from e

        duration = time.time() - start
        self._persist_checkpoint(
            PipelineStep.ASSEMBLY, [str(result.output_path)], duration, cost=0.0
        )

        if result.warnings:
            self._warnings.extend(result.warnings)

        return result.output_path

    # --- Parallel Execution ---

    async def _parallel_transcribe_separate(
        self,
        audio_path: Path,
        transcription_path: Path,
        basename: str,
    ) -> tuple[TranscriptionResult, SeparationResult]:
        """Run transcription and separation in parallel using asyncio.gather."""
        logger.info("Running transcription and separation in parallel")

        async def _do_transcribe() -> TranscriptionResult:
            result = await self._transcribe(audio_path)
            self._save_transcription(result, transcription_path)
            return result

        async def _do_separate() -> SeparationResult:
            return await self._separate(audio_path, self._temp_dir / "audio")

        transcription, separation = await asyncio.gather(
            _do_transcribe(), _do_separate()
        )
        return transcription, separation

    # --- Checkpoint Management ---

    async def _handle_checkpoint_resume(
        self, input_path: Path
    ) -> PipelineStep | None:
        """Handle checkpoint resume logic.

        If a checkpoint exists, validates it and returns the last valid step.
        Returns None if no valid checkpoint or starting fresh.
        """
        if not self._checkpoint_path.exists():
            return None

        try:
            checkpoint = load_checkpoint(self._checkpoint_path)
        except (ValueError, KeyError, Exception) as e:
            logger.warning("Invalid checkpoint file, starting fresh: %s", e)
            return None

        # Validate that checkpoint input matches current input
        if checkpoint.input_file != str(input_path):
            logger.info("Checkpoint is for a different input file, starting fresh")
            return None

        # Validate file integrity
        valid_step = validate_checkpoint(checkpoint)
        if valid_step is None:
            logger.info("No valid checkpoint steps found, starting fresh")
            return None

        logger.info(
            "Valid checkpoint found. Last completed step: %s at %s",
            valid_step.value,
            checkpoint.steps[valid_step].completed_at.isoformat(),
        )
        self._checkpoint = checkpoint
        return valid_step

    def _persist_checkpoint(
        self,
        step: PipelineStep,
        output_files: list[str],
        duration: float,
        cost: float,
    ) -> None:
        """Persist checkpoint after a step completes successfully."""
        if self._checkpoint is None or self._checkpoint_path is None:
            return

        step_checkpoint = StepCheckpoint(
            step=step,
            completed_at=datetime.now(timezone.utc),
            output_files=output_files,
            duration_seconds=duration,
            cost_brl=cost,
        )
        self._checkpoint.steps[step] = step_checkpoint
        self._checkpoint.last_completed_step = step

        save_checkpoint(self._checkpoint, self._checkpoint_path)
        logger.info("Checkpoint saved: step '%s' completed", step.value)

    def _completed_steps(self) -> set[PipelineStep]:
        """Return set of completed steps from the current checkpoint."""
        if self._checkpoint is None:
            return set()
        return set(self._checkpoint.steps.keys())

    # --- Temp Directory Management ---

    def _setup_temp_dir(self) -> None:
        """Create temp directory structure per design spec.

        If the temp directory already exists, removes it and creates fresh.
        Subdirectories: audio/, transcription/, translation/, synthesis/,
                        subtitles/, video/, sync/
        """
        if self._temp_dir.exists():
            shutil.rmtree(self._temp_dir)

        self._ensure_temp_subdirs()
        logger.info("Temp directory created: %s", self._temp_dir)

    def _ensure_temp_subdirs(self) -> None:
        """Ensure all temp subdirectories exist (creates missing ones)."""
        subdirs = [
            "audio",
            "transcription",
            "translation",
            "synthesis",
            "subtitles",
            "video",
            "sync",
        ]
        for subdir in subdirs:
            (self._temp_dir / subdir).mkdir(parents=True, exist_ok=True)

    def _cleanup_temp_dir(self) -> None:
        """Remove temp directory and all its contents."""
        if self._temp_dir and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir)
            logger.info("Temp directory removed: %s", self._temp_dir)

    # --- Data Persistence Helpers ---

    def _save_transcription(
        self, result: TranscriptionResult, path: Path
    ) -> None:
        """Save transcription result to JSON for checkpoint recovery."""
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "source_language": result.source_language,
            "total_duration_ms": result.total_duration_ms,
            "warnings": result.warnings,
            "segments": [
                {
                    "id": s.id,
                    "start_ms": s.start_ms,
                    "end_ms": s.end_ms,
                    "text": s.text,
                    "speaker": s.speaker,
                    "confidence": s.confidence,
                }
                for s in result.segments
            ],
        }
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _load_transcription(self, path: Path) -> TranscriptionResult:
        """Load transcription result from JSON."""
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
        segments = [
            Segment(
                id=s["id"],
                start_ms=s["start_ms"],
                end_ms=s["end_ms"],
                text=s["text"],
                speaker=s.get("speaker"),
                confidence=s.get("confidence", 1.0),
            )
            for s in data["segments"]
        ]
        return TranscriptionResult(
            source_language=data["source_language"],
            segments=segments,
            total_duration_ms=data["total_duration_ms"],
            warnings=data.get("warnings", []),
        )

    def _save_segments(self, segments: list[Segment], path: Path) -> None:
        """Save translated segments to JSON."""
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        data = [
            {
                "id": s.id,
                "start_ms": s.start_ms,
                "end_ms": s.end_ms,
                "text": s.text,
                "speaker": s.speaker,
                "confidence": s.confidence,
            }
            for s in segments
        ]
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _load_segments(self, path: Path) -> list[Segment]:
        """Load segments from JSON."""
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
        return [
            Segment(
                id=s["id"],
                start_ms=s["start_ms"],
                end_ms=s["end_ms"],
                text=s["text"],
                speaker=s.get("speaker"),
                confidence=s.get("confidence", 1.0),
            )
            for s in data
        ]

    def _load_synthesized_segments(
        self,
        translated_segments: list[Segment],
        synthesis_dir: Path,
        basename: str,
    ) -> list[SynthesizedSegment]:
        """Reconstruct synthesized segments from checkpoint."""
        results = []
        for i, seg in enumerate(translated_segments):
            audio_path = synthesis_dir / f"{basename}_seg_{i:03d}.mp3"
            if audio_path.exists():
                results.append(
                    SynthesizedSegment(
                        segment=seg,
                        audio_path=audio_path,
                        audio_duration_ms=seg.duration_ms,
                        sample_rate=44100,
                        bit_depth=16,
                    )
                )
        return results

    def _build_synced_audio(
        self,
        sync_results: list[SyncResult],
        synthesized_segments: list[SynthesizedSegment],
        total_duration_ms: int,
        output_path: Path,
    ) -> Path:
        """Build the final synced voice audio from individual segments.

        Creates a silent base track of the original duration, then overlays
        each synthesized segment at its calculated position with speed adjustment.

        Args:
            sync_results: List of SyncResult with timing for each segment.
            synthesized_segments: Synthesized audio segments to place.
            total_duration_ms: Total duration of the original audio in ms.
            output_path: Path to write the output WAV file.

        Returns:
            Path to the generated synced WAV file.
        """
        from pydub import AudioSegment

        # Create silent base track matching original video duration
        base = AudioSegment.silent(duration=total_duration_ms, frame_rate=44100)

        if not sync_results:
            # No segments to overlay — export silence
            output_path.parent.mkdir(parents=True, exist_ok=True)
            base.export(str(output_path), format="wav")
            return output_path

        # Build a map from segment_id to SynthesizedSegment for lookup
        synth_map = {s.segment.id: s for s in synthesized_segments}

        for result in sync_results:
            synth = synth_map.get(result.segment_id)
            if synth is None or not synth.audio_path.exists():
                continue

            try:
                # Load the synthesized audio
                segment_audio = AudioSegment.from_file(str(synth.audio_path))
            except Exception as e:
                logger.warning(
                    "Could not load audio for segment %s: %s — skipping",
                    result.segment_id,
                    e,
                )
                self._warnings.append(
                    f"Segment {result.segment_id}: could not load audio for sync overlay"
                )
                continue

            # Apply speed adjustment if needed
            if result.speed_factor > 1.0:
                # Speed up by changing frame rate then converting back
                new_frame_rate = int(segment_audio.frame_rate * result.speed_factor)
                segment_audio = segment_audio._spawn(
                    segment_audio.raw_data,
                    overrides={"frame_rate": new_frame_rate},
                )
                segment_audio = segment_audio.set_frame_rate(44100)

            # Overlay at the calculated start position
            position_ms = result.start_time_ms
            if position_ms < len(base):
                base = base.overlay(segment_audio, position=position_ms)

        # Export as WAV
        output_path.parent.mkdir(parents=True, exist_ok=True)
        base.export(str(output_path), format="wav")

        logger.info(
            "Synced audio built: %d segments overlaid, duration=%dms, path=%s",
            len(sync_results),
            total_duration_ms,
            output_path,
        )

        return output_path

    def _build_synced_audio_path(self, sync_dir: Path, basename: str) -> Path:
        """Return the path for the synced audio output."""
        return sync_dir / f"{basename}_synced.wav"


# --- Module-level Helpers ---


def _get_remediation(error: Exception) -> str:
    """Get an actionable remediation suggestion based on error type."""
    error_str = str(error).lower()

    if "api_key" in error_str or "401" in error_str or "403" in error_str:
        return "Check API key validity for the failing service."
    elif "timeout" in error_str or "timed out" in error_str:
        return "Check internet connection and retry. Consider increasing timeout."
    elif (
        "disk" in error_str
        or "space" in error_str
        or "no space" in error_str
        or isinstance(error, OSError)
    ):
        return "Free disk space and retry."
    elif "connection" in error_str or "network" in error_str:
        return "Check internet connection and retry."
    elif "permission" in error_str:
        return "Check file permissions for the output directory."
    elif "ffmpeg" in error_str or "ffprobe" in error_str:
        return "Ensure FFmpeg is installed and available in PATH."
    else:
        return "Review the error details and retry. Check logs for more information."

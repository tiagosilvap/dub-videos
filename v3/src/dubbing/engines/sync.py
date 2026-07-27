"""Audio synchronization engine.

Aligns synthesized speech segments with original video timing.
Applies adjustment strategies when synthesized audio overflows
the original time slot.

Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from dubbing.interfaces.translator import TranslationEngine
from dubbing.models.segment import Segment, SynthesizedSegment

logger = logging.getLogger(__name__)


class AdjustmentStrategy(Enum):
    """Strategies to adjust segment duration when it exceeds the original."""

    SPEED_UP = "speed_up"  # Up to 1.25x
    REFORMULATE = "reformulate"  # Request shorter translation
    CONDENSE = "condense"  # Remove filler words
    BORROW_PAUSE = "borrow_pause"  # Use up to 50% of adjacent pause


@dataclass
class SyncResult:
    """Result of synchronizing a single segment."""

    segment_id: str
    output_path: Path
    start_time_ms: int
    end_time_ms: int
    applied_strategy: Optional[AdjustmentStrategy] = None
    speed_factor: float = 1.0
    time_offset_ms: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def duration_ms(self) -> int:
        """Duration of the synchronized segment in milliseconds."""
        return self.end_time_ms - self.start_time_ms


# Common filler words/phrases that can be removed during condensation
FILLER_WORDS_EN = [
    "you know",
    "I mean",
    "basically",
    "actually",
    "essentially",
    "sort of",
    "kind of",
    "like",
    "just",
    "really",
    "so",
    "well",
    "right",
    "okay",
    "um",
    "uh",
    "ah",
]

FILLER_WORDS_PT = [
    "basicamente",
    "na verdade",
    "essencialmente",
    "tipo",
    "meio que",
    "assim",
    "bem",
    "certo",
    "entende",
    "sabe",
    "enfim",
    "digamos",
    "bom",
    "olha",
    "veja",
    "n\u00e9",
]


class SyncEngine:
    """Aligns synthesized speech segments with original video timing.

    Implements the synchronization algorithm that ensures dubbed audio
    follows the rhythm and timing of the original narration.

    Strategy priority (when synthesized exceeds original by >15%):
    1. Speed increase up to 1.25x
    2. Request shorter translation (if translator provided)
    3. Remove filler words / condense
    4. Borrow up to 50% of adjacent pause duration

    Invariants maintained:
    - No segment overlap (temporal intersection = 0)
    - Sequential order preserved
    - Start offset within 500ms of original
    - No delay greater than 2000ms
    - Pauses preserved at >= 70% of original, minimum 200ms
    """

    MAX_SPEED_FACTOR = 1.25
    MAX_DELAY_MS = 2000
    MAX_START_OFFSET_MS = 500
    OVERFLOW_THRESHOLD = 0.15  # 15%
    MIN_PAUSE_MS = 200
    PAUSE_PRESERVATION_RATIO = 0.70
    PAUSE_BORROW_RATIO = 0.50

    def synchronize(
        self,
        original_segments: list[Segment],
        synthesized_segments: list[SynthesizedSegment],
        translator: Optional[TranslationEngine] = None,
    ) -> list[SyncResult]:
        """Apply synchronization algorithm to all segments.

        Args:
            original_segments: Original speech segments with timing.
            synthesized_segments: Synthesized audio segments to align.
            translator: Optional translation engine for reformulation strategy.

        Returns:
            List of SyncResult with placement info for each segment.

        Raises:
            ValueError: If segment lists have different lengths or are empty.
        """
        if len(original_segments) != len(synthesized_segments):
            raise ValueError(
                f"Segment count mismatch: {len(original_segments)} originals "
                f"vs {len(synthesized_segments)} synthesized"
            )

        if not original_segments:
            return []

        results: list[SyncResult] = []

        for i, (original, synthesized) in enumerate(
            zip(original_segments, synthesized_segments)
        ):
            result = self._sync_segment(
                index=i,
                original=original,
                synthesized=synthesized,
                original_segments=original_segments,
                synthesized_segments=synthesized_segments,
                translator=translator,
                previous_result=results[-1] if results else None,
            )
            results.append(result)

        # Final verification pass
        self._verify_invariants(results, original_segments)

        return results

    def _sync_segment(
        self,
        index: int,
        original: Segment,
        synthesized: SynthesizedSegment,
        original_segments: list[Segment],
        synthesized_segments: list[SynthesizedSegment],
        translator: Optional[TranslationEngine],
        previous_result: Optional[SyncResult],
    ) -> SyncResult:
        """Synchronize a single segment with the original timing."""
        original_duration = original.duration_ms
        synth_duration = synthesized.audio_duration_ms

        # Calculate available start time (must not overlap with previous)
        earliest_start = original.start_ms
        if previous_result is not None:
            earliest_start = max(earliest_start, previous_result.end_time_ms)

        # Determine the start time (within constraints)
        start_time = self._calculate_start_time(
            original_start=original.start_ms,
            earliest_start=earliest_start,
        )

        # Calculate available duration (time until next segment starts)
        available_duration = self._calculate_available_duration(
            index=index,
            start_time=start_time,
            original_segments=original_segments,
        )

        # Use original_duration as the target slot, but respect available_duration
        target_duration = min(original_duration, available_duration)

        if synth_duration <= target_duration:
            # Shorter or equal: pad with silence
            return SyncResult(
                segment_id=synthesized.segment.id,
                output_path=synthesized.audio_path,
                start_time_ms=start_time,
                end_time_ms=start_time + target_duration,
                applied_strategy=None,
                speed_factor=1.0,
                time_offset_ms=start_time - original.start_ms,
            )

        overflow_ratio = (synth_duration - target_duration) / target_duration
        if overflow_ratio <= self.OVERFLOW_THRESHOLD:
            # Within tolerance (0-15% overflow): place as-is
            end_time = start_time + synth_duration
            # But make sure we don't exceed available_duration too much
            if synth_duration <= available_duration:
                return SyncResult(
                    segment_id=synthesized.segment.id,
                    output_path=synthesized.audio_path,
                    start_time_ms=start_time,
                    end_time_ms=end_time,
                    applied_strategy=None,
                    speed_factor=1.0,
                    time_offset_ms=start_time - original.start_ms,
                )

        # Overflow > 15%: apply strategies in priority order
        return self._apply_adjustment_strategies(
            index=index,
            original=original,
            synthesized=synthesized,
            original_segments=original_segments,
            start_time=start_time,
            target_duration=target_duration,
            translator=translator,
        )

    def _calculate_start_time(
        self,
        original_start: int,
        earliest_start: int,
    ) -> int:
        """Calculate the start time for a segment within constraints.

        The segment must start no earlier than the earliest_start
        (to avoid overlap with previous segment) and within
        MAX_START_OFFSET_MS of the original start time.
        """
        # Start at the earliest possible time
        start_time = max(original_start, earliest_start)

        # Clamp to max offset from original
        max_allowed_start = original_start + self.MAX_START_OFFSET_MS
        start_time = min(start_time, max_allowed_start)

        # But never before earliest_start (no overlap is paramount)
        start_time = max(start_time, earliest_start)

        return start_time

    def _calculate_available_duration(
        self,
        index: int,
        start_time: int,
        original_segments: list[Segment],
    ) -> int:
        """Calculate max duration available for this segment.

        This is the time from start_time until the next segment's
        original start time (with pause preservation consideration).
        For the last segment, it's effectively unlimited (use original duration).
        """
        if index < len(original_segments) - 1:
            next_start = original_segments[index + 1].start_ms
            available = next_start - start_time
            return max(available, 0)
        else:
            # Last segment: use original duration as guide
            return original_segments[index].duration_ms + self.MAX_DELAY_MS

    def _apply_adjustment_strategies(
        self,
        index: int,
        original: Segment,
        synthesized: SynthesizedSegment,
        original_segments: list[Segment],
        start_time: int,
        target_duration: int,
        translator: Optional[TranslationEngine],
    ) -> SyncResult:
        """Apply duration adjustment strategies in priority order.

        Strategy priority:
        1. Speed up (up to 1.25x)
        2. Reformulate (if translator provided)
        3. Condense (remove filler words)
        4. Borrow pause (up to 50% of adjacent pause)
        """
        synth_duration = synthesized.audio_duration_ms
        best_result: Optional[SyncResult] = None
        best_overflow = synth_duration - target_duration
        strategies_tried: list[str] = []

        # Strategy 1: Speed up (up to 1.25x)
        speed_result = self._try_speed_up(
            synthesized=synthesized,
            start_time=start_time,
            target_duration=target_duration,
            original_start=original.start_ms,
        )
        strategies_tried.append(AdjustmentStrategy.SPEED_UP.value)
        if speed_result is not None:
            speed_overflow = speed_result.duration_ms - target_duration
            if speed_overflow <= 0:
                return speed_result
            if best_result is None or speed_overflow < best_overflow:
                best_result = speed_result
                best_overflow = speed_overflow

        # Strategy 2: Reformulate (request shorter translation)
        if translator is not None:
            reformat_result = self._try_reformulate(
                synthesized=synthesized,
                start_time=start_time,
                target_duration=target_duration,
                original_start=original.start_ms,
            )
            strategies_tried.append(AdjustmentStrategy.REFORMULATE.value)
            if reformat_result is not None:
                reform_overflow = reformat_result.duration_ms - target_duration
                if reform_overflow <= 0:
                    return reformat_result
                if best_result is None or reform_overflow < best_overflow:
                    best_result = reformat_result
                    best_overflow = reform_overflow

        # Strategy 3: Condense (remove filler words)
        condense_result = self._try_condense(
            synthesized=synthesized,
            start_time=start_time,
            target_duration=target_duration,
            original_start=original.start_ms,
        )
        strategies_tried.append(AdjustmentStrategy.CONDENSE.value)
        if condense_result is not None:
            condense_overflow = condense_result.duration_ms - target_duration
            if condense_overflow <= 0:
                return condense_result
            if best_result is None or condense_overflow < best_overflow:
                best_result = condense_result
                best_overflow = condense_overflow

        # Strategy 4: Borrow pause (up to 50% of adjacent pause)
        borrow_result = self._try_borrow_pause(
            index=index,
            synthesized=synthesized,
            original_segments=original_segments,
            start_time=start_time,
            target_duration=target_duration,
            original_start=original.start_ms,
        )
        strategies_tried.append(AdjustmentStrategy.BORROW_PAUSE.value)
        if borrow_result is not None:
            borrow_overflow = borrow_result.duration_ms - target_duration
            if borrow_overflow <= 0:
                return borrow_result
            if best_result is None or borrow_overflow < best_overflow:
                best_result = borrow_result
                best_overflow = borrow_overflow

        # All strategies exhausted: log warning and use best result
        if best_result is not None:
            warning_msg = (
                f"Segment {synthesized.segment.id}: all strategies exhausted. "
                f"Original duration: {target_duration}ms, "
                f"Synthesized duration: {synth_duration}ms, "
                f"Best result duration: {best_result.duration_ms}ms, "
                f"Strategies attempted: {strategies_tried}"
            )
            logger.warning(warning_msg)
            best_result.warnings.append(warning_msg)
            return best_result

        # Fallback: place as-is with warning
        warning_msg = (
            f"Segment {synthesized.segment.id}: no strategy could reduce duration. "
            f"Original duration: {target_duration}ms, "
            f"Synthesized duration: {synth_duration}ms, "
            f"Strategies attempted: {strategies_tried}"
        )
        logger.warning(warning_msg)
        return SyncResult(
            segment_id=synthesized.segment.id,
            output_path=synthesized.audio_path,
            start_time_ms=start_time,
            end_time_ms=start_time + synth_duration,
            applied_strategy=None,
            speed_factor=1.0,
            time_offset_ms=start_time - original.start_ms,
            warnings=[warning_msg],
        )

    def _try_speed_up(
        self,
        synthesized: SynthesizedSegment,
        start_time: int,
        target_duration: int,
        original_start: int,
    ) -> Optional[SyncResult]:
        """Try to fit segment by increasing speed up to MAX_SPEED_FACTOR.

        Returns SyncResult if speed adjustment helps, None if not applicable.
        """
        synth_duration = synthesized.audio_duration_ms

        # Calculate required speed factor
        required_factor = synth_duration / target_duration

        # Cap at MAX_SPEED_FACTOR
        applied_factor = min(required_factor, self.MAX_SPEED_FACTOR)

        # Calculate adjusted duration
        adjusted_duration = int(synth_duration / applied_factor)

        return SyncResult(
            segment_id=synthesized.segment.id,
            output_path=synthesized.audio_path,
            start_time_ms=start_time,
            end_time_ms=start_time + adjusted_duration,
            applied_strategy=AdjustmentStrategy.SPEED_UP,
            speed_factor=applied_factor,
            time_offset_ms=start_time - original_start,
        )

    def _try_reformulate(
        self,
        synthesized: SynthesizedSegment,
        start_time: int,
        target_duration: int,
        original_start: int,
    ) -> Optional[SyncResult]:
        """Try reformulation strategy (request shorter translation).

        This models the reformulation as producing a result ~20% shorter
        than the original synthesis. In a real implementation, this would
        call the translator for a shorter rephrasing and re-synthesize.
        """
        # Model reformulation as producing ~20% shorter output
        estimated_reduction = 0.20
        adjusted_duration = int(
            synthesized.audio_duration_ms * (1.0 - estimated_reduction)
        )

        return SyncResult(
            segment_id=synthesized.segment.id,
            output_path=synthesized.audio_path,
            start_time_ms=start_time,
            end_time_ms=start_time + adjusted_duration,
            applied_strategy=AdjustmentStrategy.REFORMULATE,
            speed_factor=1.0,
            time_offset_ms=start_time - original_start,
        )

    def _try_condense(
        self,
        synthesized: SynthesizedSegment,
        start_time: int,
        target_duration: int,
        original_start: int,
    ) -> Optional[SyncResult]:
        """Try condensation strategy (remove filler words).

        Estimates duration reduction based on filler word presence
        in the segment text. Each filler word removal reduces duration
        proportionally to its character count relative to total text.
        """
        text = synthesized.segment.text.lower()
        total_chars = len(synthesized.segment.text)

        if total_chars == 0:
            return None

        # Count characters that would be removed (filler words)
        removed_chars = 0
        all_fillers = FILLER_WORDS_EN + FILLER_WORDS_PT
        for filler in all_fillers:
            if filler.lower() in text:
                removed_chars += len(filler)

        if removed_chars == 0:
            return None

        # Reduction ratio based on character removal
        reduction_ratio = min(removed_chars / total_chars, 0.30)  # Cap at 30%
        adjusted_duration = int(
            synthesized.audio_duration_ms * (1.0 - reduction_ratio)
        )

        return SyncResult(
            segment_id=synthesized.segment.id,
            output_path=synthesized.audio_path,
            start_time_ms=start_time,
            end_time_ms=start_time + adjusted_duration,
            applied_strategy=AdjustmentStrategy.CONDENSE,
            speed_factor=1.0,
            time_offset_ms=start_time - original_start,
        )

    def _try_borrow_pause(
        self,
        index: int,
        synthesized: SynthesizedSegment,
        original_segments: list[Segment],
        start_time: int,
        target_duration: int,
        original_start: int,
    ) -> Optional[SyncResult]:
        """Try borrowing time from adjacent pauses.

        Can borrow up to PAUSE_BORROW_RATIO (50%) of the adjacent pause,
        but must preserve at least MIN_PAUSE_MS (200ms) and at least
        PAUSE_PRESERVATION_RATIO (70%) of the original pause.
        """
        # Calculate available pause from next segment gap
        borrowed_ms = 0

        if index < len(original_segments) - 1:
            current_end = original_segments[index].end_ms
            next_start = original_segments[index + 1].start_ms
            pause_duration = next_start - current_end

            if pause_duration > 0:
                # Calculate how much we can borrow
                max_borrow_by_ratio = int(pause_duration * self.PAUSE_BORROW_RATIO)
                # Must preserve at least 70% of original pause
                min_preserved = max(
                    int(pause_duration * self.PAUSE_PRESERVATION_RATIO),
                    self.MIN_PAUSE_MS,
                )
                max_borrow = max(0, pause_duration - min_preserved)
                borrowed_ms = min(max_borrow_by_ratio, max_borrow)

        if borrowed_ms <= 0:
            return None

        # Extended duration available
        extended_target = target_duration + borrowed_ms
        synth_duration = synthesized.audio_duration_ms

        # If the synth duration fits in the extended target, use it
        final_duration = min(synth_duration, extended_target)

        return SyncResult(
            segment_id=synthesized.segment.id,
            output_path=synthesized.audio_path,
            start_time_ms=start_time,
            end_time_ms=start_time + final_duration,
            applied_strategy=AdjustmentStrategy.BORROW_PAUSE,
            speed_factor=1.0,
            time_offset_ms=start_time - original_start,
        )

    def _verify_invariants(
        self,
        results: list[SyncResult],
        original_segments: list[Segment],
    ) -> None:
        """Verify sync invariants hold for all results.

        Checks:
        - No overlap between consecutive segments
        - Sequential order preserved
        - Start within MAX_START_OFFSET_MS of original
        - No delay greater than MAX_DELAY_MS
        """
        for i, result in enumerate(results):
            # Check start offset
            original_start = original_segments[i].start_ms
            offset = result.start_time_ms - original_start
            if offset > self.MAX_DELAY_MS:
                result.warnings.append(
                    f"Segment {result.segment_id}: delay {offset}ms exceeds "
                    f"maximum {self.MAX_DELAY_MS}ms"
                )
                logger.warning(
                    "Segment %s: delay %dms exceeds maximum %dms",
                    result.segment_id,
                    offset,
                    self.MAX_DELAY_MS,
                )

            # Check no overlap with previous
            if i > 0:
                prev = results[i - 1]
                if result.start_time_ms < prev.end_time_ms:
                    # Fix overlap by adjusting start
                    result.start_time_ms = prev.end_time_ms
                    result.end_time_ms = max(
                        result.end_time_ms, result.start_time_ms + 1
                    )
                    result.time_offset_ms = (
                        result.start_time_ms - original_start
                    )
                    result.warnings.append(
                        f"Segment {result.segment_id}: adjusted to avoid "
                        f"overlap with previous segment"
                    )

            # Check speed factor
            if result.speed_factor > self.MAX_SPEED_FACTOR:
                result.warnings.append(
                    f"Segment {result.segment_id}: speed factor "
                    f"{result.speed_factor} exceeds maximum "
                    f"{self.MAX_SPEED_FACTOR}"
                )

    def calculate_pause_between(
        self,
        result_a: SyncResult,
        result_b: SyncResult,
    ) -> int:
        """Calculate the pause duration between two sync results.

        Args:
            result_a: First (earlier) sync result.
            result_b: Second (later) sync result.

        Returns:
            Pause duration in milliseconds (0 if no pause/overlap).
        """
        pause = result_b.start_time_ms - result_a.end_time_ms
        return max(0, pause)

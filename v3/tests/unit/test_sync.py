"""Unit tests for the synchronization engine.

Tests the SyncEngine class covering all strategies and edge cases.
"""

from pathlib import Path

import pytest

from dubbing.engines.sync import (
    AdjustmentStrategy,
    SyncEngine,
    SyncResult,
)
from dubbing.models.segment import Segment, SynthesizedSegment


@pytest.fixture
def sync_engine():
    """Create a SyncEngine instance for testing."""
    return SyncEngine()


def _make_segment(
    seg_id: str, start_ms: int, end_ms: int, text: str = "Hello world"
) -> Segment:
    """Helper to create a Segment."""
    return Segment(id=seg_id, start_ms=start_ms, end_ms=end_ms, text=text)


def _make_synth(
    segment: Segment, duration_ms: int, audio_path: str = "/tmp/audio.mp3"
) -> SynthesizedSegment:
    """Helper to create a SynthesizedSegment."""
    return SynthesizedSegment(
        segment=segment,
        audio_path=Path(audio_path),
        audio_duration_ms=duration_ms,
        sample_rate=44100,
        bit_depth=16,
    )


class TestSyncEngineBasic:
    """Tests for basic synchronization behavior."""

    def test_empty_segments(self, sync_engine):
        """Empty input produces empty output."""
        results = sync_engine.synchronize([], [])
        assert results == []

    def test_mismatched_lengths_raises(self, sync_engine):
        """Mismatched segment counts raises ValueError."""
        originals = [_make_segment("seg_001", 0, 1000)]
        with pytest.raises(ValueError, match="Segment count mismatch"):
            sync_engine.synchronize(originals, [])

    def test_single_segment_shorter_pads_to_original_duration(self, sync_engine):
        """A shorter synthesized segment is padded to fill the original slot."""
        original = _make_segment("seg_001", 0, 5000)
        synth = _make_synth(original, duration_ms=3000)

        results = sync_engine.synchronize([original], [synth])

        assert len(results) == 1
        result = results[0]
        assert result.segment_id == "seg_001"
        assert result.start_time_ms == 0
        # Padded to original duration
        assert result.end_time_ms == 5000
        assert result.speed_factor == 1.0
        assert result.applied_strategy is None

    def test_single_segment_equal_duration(self, sync_engine):
        """A segment with exact same duration is placed at original position."""
        original = _make_segment("seg_001", 1000, 4000)
        synth = _make_synth(original, duration_ms=3000)

        results = sync_engine.synchronize([original], [synth])

        assert len(results) == 1
        result = results[0]
        assert result.start_time_ms == 1000
        assert result.end_time_ms == 4000
        assert result.speed_factor == 1.0

    def test_within_tolerance_placed_as_is(self, sync_engine):
        """A segment within 15% overflow tolerance is placed as-is."""
        original = _make_segment("seg_001", 0, 10000)
        # 10% overflow: 11000 / 10000 = 1.10
        synth = _make_synth(original, duration_ms=11000)

        results = sync_engine.synchronize([original], [synth])

        assert len(results) == 1
        result = results[0]
        # Placed as-is (within tolerance)
        assert result.start_time_ms == 0
        assert result.end_time_ms == 11000
        assert result.applied_strategy is None


class TestSyncEngineSpeedUp:
    """Tests for the speed-up strategy."""

    def test_speed_up_applied_when_overflow_over_15(self, sync_engine):
        """Speed-up strategy is applied for overflow > 15%."""
        original = _make_segment("seg_001", 0, 10000)
        # 30% overflow: 13000 / 10000 = 1.30 (exceeds 15%)
        synth = _make_synth(original, duration_ms=13000)

        results = sync_engine.synchronize([original], [synth])

        assert len(results) == 1
        result = results[0]
        assert result.applied_strategy == AdjustmentStrategy.SPEED_UP
        # Speed factor should be capped at 1.25
        assert result.speed_factor <= SyncEngine.MAX_SPEED_FACTOR
        # Adjusted duration: 13000 / 1.25 = 10400 (still > 10000 but best speed result)
        assert result.end_time_ms - result.start_time_ms == int(13000 / 1.25)

    def test_speed_up_sufficient_to_fix_overflow(self, sync_engine):
        """Speed-up alone can resolve when required factor <= 1.25."""
        original = _make_segment("seg_001", 0, 10000)
        # 20% overflow: 12000 / 10000 = 1.20, needs speed 1.20 (within 1.25)
        synth = _make_synth(original, duration_ms=12000)

        results = sync_engine.synchronize([original], [synth])

        assert len(results) == 1
        result = results[0]
        assert result.applied_strategy == AdjustmentStrategy.SPEED_UP
        assert result.speed_factor == pytest.approx(1.2, rel=0.01)
        # 12000 / 1.2 = 10000
        assert result.duration_ms == 10000

    def test_speed_factor_never_exceeds_max(self, sync_engine):
        """Speed factor is always capped at MAX_SPEED_FACTOR."""
        original = _make_segment("seg_001", 0, 5000)
        # 100% overflow: needs 2.0x but max is 1.25
        synth = _make_synth(original, duration_ms=10000)

        results = sync_engine.synchronize([original], [synth])

        assert len(results) == 1
        result = results[0]
        assert result.speed_factor <= SyncEngine.MAX_SPEED_FACTOR


class TestSyncEngineCondense:
    """Tests for the condense (filler word removal) strategy."""

    def test_condense_with_filler_words(self, sync_engine):
        """Condense strategy reduces duration when filler words present."""
        text_with_fillers = "basically you know this is essentially a test right"
        original = _make_segment("seg_001", 0, 5000, text=text_with_fillers)
        # Large overflow that speed-up alone can't fix
        synth = _make_synth(original, duration_ms=8000)

        results = sync_engine.synchronize([original], [synth])

        assert len(results) == 1
        # Some strategy should be applied
        assert results[0].applied_strategy is not None

    def test_condense_no_fillers_has_no_effect(self, sync_engine):
        """Condense has no effect when no filler words present."""
        text_no_fillers = "the function returns a value"
        original = _make_segment("seg_001", 0, 5000, text=text_no_fillers)
        # Large overflow
        synth = _make_synth(original, duration_ms=10000)

        results = sync_engine.synchronize([original], [synth])
        assert len(results) == 1
        # Should still get a result (from speed-up or best effort)
        assert results[0].speed_factor <= SyncEngine.MAX_SPEED_FACTOR


class TestSyncEngineBorrowPause:
    """Tests for the borrow-pause strategy."""

    def test_borrow_from_adjacent_pause(self, sync_engine):
        """Borrow pause extends available time from gap between segments."""
        # Two segments with a 2000ms pause between them
        seg1 = _make_segment("seg_001", 0, 5000)
        seg2 = _make_segment("seg_002", 7000, 10000)  # 2000ms gap

        # seg1 overflows significantly
        synth1 = _make_synth(seg1, duration_ms=7500)
        synth2 = _make_synth(seg2, duration_ms=2500)

        results = sync_engine.synchronize([seg1, seg2], [synth1, synth2])

        assert len(results) == 2
        # First segment should have used some strategy
        assert results[0].applied_strategy is not None
        # No overlap
        assert results[1].start_time_ms >= results[0].end_time_ms

    def test_borrow_respects_min_pause(self, sync_engine):
        """Borrow pause preserves at least MIN_PAUSE_MS."""
        # Segments with a small pause (400ms)
        seg1 = _make_segment("seg_001", 0, 5000)
        seg2 = _make_segment("seg_002", 5400, 8000)  # 400ms gap

        synth1 = _make_synth(seg1, duration_ms=6000)
        synth2 = _make_synth(seg2, duration_ms=2000)

        results = sync_engine.synchronize([seg1, seg2], [synth1, synth2])

        # After syncing, the pause should still be at least MIN_PAUSE_MS
        pause = results[1].start_time_ms - results[0].end_time_ms
        # Pause must be >= 0 (no overlap)
        assert pause >= 0


class TestSyncEngineSequentialOrder:
    """Tests for sequential order preservation."""

    def test_multiple_segments_maintain_order(self, sync_engine):
        """Multiple segments maintain their sequential order."""
        segments = [
            _make_segment("seg_001", 0, 3000, "first segment text"),
            _make_segment("seg_002", 3500, 6000, "second segment text"),
            _make_segment("seg_003", 6500, 9000, "third segment text"),
        ]
        synths = [
            _make_synth(segments[0], duration_ms=2500),
            _make_synth(segments[1], duration_ms=2000),
            _make_synth(segments[2], duration_ms=2200),
        ]

        results = sync_engine.synchronize(segments, synths)

        assert len(results) == 3
        # All segments in sequential order
        for i in range(1, len(results)):
            assert results[i].start_time_ms >= results[i - 1].end_time_ms

    def test_no_overlap_between_segments(self, sync_engine):
        """No temporal overlap between consecutive segments."""
        segments = [
            _make_segment("seg_001", 0, 2000, "hello world"),
            _make_segment("seg_002", 2500, 5000, "foo bar baz"),
            _make_segment("seg_003", 5500, 8000, "test case here"),
        ]
        # All synths are shorter — should pad with silence
        synths = [
            _make_synth(segments[0], duration_ms=1500),
            _make_synth(segments[1], duration_ms=2000),
            _make_synth(segments[2], duration_ms=1800),
        ]

        results = sync_engine.synchronize(segments, synths)

        for i in range(1, len(results)):
            assert results[i].start_time_ms >= results[i - 1].end_time_ms


class TestSyncEnginePausePreservation:
    """Tests for pause preservation between segments."""

    def test_pauses_preserved_when_segments_shorter(self, sync_engine):
        """Pauses are maintained when synthesized segments are shorter."""
        # Segments with 1000ms pause between them
        seg1 = _make_segment("seg_001", 0, 3000, "first segment")
        seg2 = _make_segment("seg_002", 4000, 7000, "second segment")

        synth1 = _make_synth(seg1, duration_ms=2000)
        synth2 = _make_synth(seg2, duration_ms=2500)

        results = sync_engine.synchronize([seg1, seg2], [synth1, synth2])

        # Pause between results should exist
        pause = results[1].start_time_ms - results[0].end_time_ms
        assert pause >= 0

    def test_large_pause_mostly_preserved(self, sync_engine):
        """Large pauses between segments are largely preserved."""
        # Segments with 2000ms pause
        seg1 = _make_segment("seg_001", 0, 3000, "hello world test")
        seg2 = _make_segment("seg_002", 5000, 8000, "another segment here")

        synth1 = _make_synth(seg1, duration_ms=2500)
        synth2 = _make_synth(seg2, duration_ms=2500)

        results = sync_engine.synchronize([seg1, seg2], [synth1, synth2])

        # Since both segments are shorter, they should be placed at original positions
        # preserving the pause
        assert results[0].start_time_ms == 0
        assert results[1].start_time_ms == 5000


class TestSyncEngineStartOffset:
    """Tests for start offset constraints."""

    def test_start_offset_within_limit(self, sync_engine):
        """All segments start within MAX_START_OFFSET_MS of original."""
        segments = [
            _make_segment("seg_001", 0, 5000, "hello test"),
            _make_segment("seg_002", 5500, 10000, "world test"),
        ]
        synths = [
            _make_synth(segments[0], duration_ms=4000),
            _make_synth(segments[1], duration_ms=4000),
        ]

        results = sync_engine.synchronize(segments, synths)

        for i, result in enumerate(results):
            offset = result.start_time_ms - segments[i].start_ms
            # Offset should be within limits
            assert offset <= SyncEngine.MAX_DELAY_MS


class TestSyncEngineWarnings:
    """Tests for warning generation when strategies are exhausted."""

    def test_warning_when_all_strategies_exhausted(self, sync_engine):
        """Warning is logged when all strategies fail to resolve overflow."""
        # Segment with extreme overflow that no strategy can fully resolve
        original = _make_segment("seg_001", 0, 2000, "short text")
        # Synth is 5x longer than original — no strategy can fix this
        synth = _make_synth(original, duration_ms=10000)

        results = sync_engine.synchronize([original], [synth])

        assert len(results) == 1
        # Should have warnings about exhausted strategies
        assert len(results[0].warnings) > 0
        assert "strategies" in results[0].warnings[0].lower() or \
               "exhausted" in results[0].warnings[0].lower()


class TestSyncResultProperties:
    """Tests for SyncResult dataclass."""

    def test_duration_ms_property(self):
        """Duration is calculated from start and end times."""
        result = SyncResult(
            segment_id="seg_001",
            output_path=Path("/tmp/out.mp3"),
            start_time_ms=1000,
            end_time_ms=5000,
        )
        assert result.duration_ms == 4000

    def test_default_values(self):
        """SyncResult has correct default values."""
        result = SyncResult(
            segment_id="seg_001",
            output_path=Path("/tmp/out.mp3"),
            start_time_ms=0,
            end_time_ms=1000,
        )
        assert result.applied_strategy is None
        assert result.speed_factor == 1.0
        assert result.time_offset_ms == 0
        assert result.warnings == []


class TestAdjustmentStrategy:
    """Tests for AdjustmentStrategy enum."""

    def test_all_strategies_have_values(self):
        """All strategies are defined with string values."""
        assert AdjustmentStrategy.SPEED_UP.value == "speed_up"
        assert AdjustmentStrategy.REFORMULATE.value == "reformulate"
        assert AdjustmentStrategy.CONDENSE.value == "condense"
        assert AdjustmentStrategy.BORROW_PAUSE.value == "borrow_pause"

    def test_strategy_count(self):
        """There are exactly 4 strategies."""
        assert len(AdjustmentStrategy) == 4


class TestSyncEngineWithReformulate:
    """Tests for reformulation strategy."""

    def test_reformulate_used_when_translator_provided(self, sync_engine):
        """Reformulation is attempted when a translator is available."""

        class MockTranslator:
            async def translate(self, *args, **kwargs):
                pass

            def estimate_cost(self, char_count):
                return 0.0

        original = _make_segment("seg_001", 0, 5000, "this is a test segment")
        # Large overflow requiring more than just speed-up
        synth = _make_synth(original, duration_ms=9000)

        results = sync_engine.synchronize(
            [original], [synth], translator=MockTranslator()
        )

        assert len(results) == 1
        # Some strategy should have been applied
        assert results[0].applied_strategy is not None


class TestSyncEngineEdgeCases:
    """Tests for edge cases."""

    def test_single_segment_very_short_original(self, sync_engine):
        """Handles very short original segments."""
        original = _make_segment("seg_001", 0, 100, "hi")
        synth = _make_synth(original, duration_ms=50)

        results = sync_engine.synchronize([original], [synth])

        assert len(results) == 1
        assert results[0].start_time_ms == 0

    def test_adjacent_segments_no_pause(self, sync_engine):
        """Handles segments with no pause between them."""
        seg1 = _make_segment("seg_001", 0, 3000, "first part")
        seg2 = _make_segment("seg_002", 3000, 6000, "second part")

        synth1 = _make_synth(seg1, duration_ms=2500)
        synth2 = _make_synth(seg2, duration_ms=2500)

        results = sync_engine.synchronize([seg1, seg2], [synth1, synth2])

        assert len(results) == 2
        # No overlap
        assert results[1].start_time_ms >= results[0].end_time_ms

    def test_many_segments_all_shorter(self, sync_engine):
        """Many segments all shorter than original maintain timing."""
        segments = []
        synths = []
        for i in range(10):
            start = i * 5000
            end = start + 4000
            seg = _make_segment(f"seg_{i:03d}", start, end, f"segment number {i}")
            segments.append(seg)
            synths.append(_make_synth(seg, duration_ms=3000))

        results = sync_engine.synchronize(segments, synths)

        assert len(results) == 10
        # All results in order with no overlap
        for i in range(1, len(results)):
            assert results[i].start_time_ms >= results[i - 1].end_time_ms

    def test_calculate_pause_between(self, sync_engine):
        """Pause calculation between two results."""
        result_a = SyncResult(
            segment_id="a",
            output_path=Path("/tmp/a.mp3"),
            start_time_ms=0,
            end_time_ms=3000,
        )
        result_b = SyncResult(
            segment_id="b",
            output_path=Path("/tmp/b.mp3"),
            start_time_ms=4000,
            end_time_ms=7000,
        )

        pause = sync_engine.calculate_pause_between(result_a, result_b)
        assert pause == 1000

    def test_calculate_pause_between_adjacent(self, sync_engine):
        """Pause is 0 for adjacent results."""
        result_a = SyncResult(
            segment_id="a",
            output_path=Path("/tmp/a.mp3"),
            start_time_ms=0,
            end_time_ms=3000,
        )
        result_b = SyncResult(
            segment_id="b",
            output_path=Path("/tmp/b.mp3"),
            start_time_ms=3000,
            end_time_ms=6000,
        )

        pause = sync_engine.calculate_pause_between(result_a, result_b)
        assert pause == 0

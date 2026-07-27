"""Unit tests for segment data models."""

from pathlib import Path

import pytest

from dubbing.models import Segment, SynthesizedSegment, TranscriptionResult


class TestSegment:
    """Tests for the Segment dataclass."""

    def test_valid_segment_creation(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello world")
        assert seg.id == "seg_001"
        assert seg.start_ms == 0
        assert seg.end_ms == 1000
        assert seg.text == "Hello world"
        assert seg.speaker is None
        assert seg.confidence == 1.0
        assert seg.warnings == []

    def test_duration_ms_property(self):
        seg = Segment(id="seg_001", start_ms=500, end_ms=2500, text="Some text")
        assert seg.duration_ms == 2000

    def test_word_count_property(self):
        seg = Segment(
            id="seg_001", start_ms=0, end_ms=1000, text="one two three four five"
        )
        assert seg.word_count == 5

    def test_word_count_single_word(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="hello")
        assert seg.word_count == 1

    def test_optional_speaker(self):
        seg = Segment(
            id="seg_001", start_ms=0, end_ms=1000, text="Hello", speaker="Speaker A"
        )
        assert seg.speaker == "Speaker A"

    def test_custom_confidence(self):
        seg = Segment(
            id="seg_001", start_ms=0, end_ms=1000, text="Hello", confidence=0.85
        )
        assert seg.confidence == 0.85

    def test_warnings_list(self):
        seg = Segment(
            id="seg_001",
            start_ms=0,
            end_ms=1000,
            text="Hello",
            warnings=["low audio quality"],
        )
        assert seg.warnings == ["low audio quality"]

    def test_validation_start_ms_ge_end_ms(self):
        with pytest.raises(ValueError, match="start_ms"):
            Segment(id="bad", start_ms=1000, end_ms=500, text="test")

    def test_validation_start_ms_equals_end_ms(self):
        with pytest.raises(ValueError, match="start_ms"):
            Segment(id="bad", start_ms=1000, end_ms=1000, text="test")

    def test_validation_empty_text(self):
        with pytest.raises(ValueError, match="text"):
            Segment(id="bad", start_ms=0, end_ms=1000, text="")

    def test_validation_whitespace_only_text(self):
        with pytest.raises(ValueError, match="text"):
            Segment(id="bad", start_ms=0, end_ms=1000, text="   ")

    def test_validation_confidence_above_1(self):
        with pytest.raises(ValueError, match="confidence"):
            Segment(id="bad", start_ms=0, end_ms=1000, text="test", confidence=1.5)

    def test_validation_confidence_below_0(self):
        with pytest.raises(ValueError, match="confidence"):
            Segment(id="bad", start_ms=0, end_ms=1000, text="test", confidence=-0.1)

    def test_confidence_boundary_0(self):
        seg = Segment(id="s", start_ms=0, end_ms=100, text="ok", confidence=0.0)
        assert seg.confidence == 0.0

    def test_confidence_boundary_1(self):
        seg = Segment(id="s", start_ms=0, end_ms=100, text="ok", confidence=1.0)
        assert seg.confidence == 1.0


class TestTranscriptionResult:
    """Tests for the TranscriptionResult dataclass."""

    def test_valid_transcription_result(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello")
        result = TranscriptionResult(
            source_language="en", segments=[seg], total_duration_ms=5000
        )
        assert result.source_language == "en"
        assert len(result.segments) == 1
        assert result.total_duration_ms == 5000
        assert result.warnings == []

    def test_segment_count_property(self):
        segs = [
            Segment(id=f"seg_{i}", start_ms=i * 1000, end_ms=(i + 1) * 1000, text=f"Word {i}")
            for i in range(5)
        ]
        result = TranscriptionResult(
            source_language="en", segments=segs, total_duration_ms=5000
        )
        assert result.segment_count == 5

    def test_segment_count_empty_list(self):
        result = TranscriptionResult(
            source_language="en", segments=[], total_duration_ms=5000
        )
        assert result.segment_count == 0

    def test_validation_empty_source_language(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello")
        with pytest.raises(ValueError, match="source_language"):
            TranscriptionResult(
                source_language="", segments=[seg], total_duration_ms=5000
            )

    def test_validation_whitespace_source_language(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello")
        with pytest.raises(ValueError, match="source_language"):
            TranscriptionResult(
                source_language="   ", segments=[seg], total_duration_ms=5000
            )

    def test_validation_zero_total_duration(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello")
        with pytest.raises(ValueError, match="total_duration_ms"):
            TranscriptionResult(
                source_language="en", segments=[seg], total_duration_ms=0
            )

    def test_validation_negative_total_duration(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello")
        with pytest.raises(ValueError, match="total_duration_ms"):
            TranscriptionResult(
                source_language="en", segments=[seg], total_duration_ms=-100
            )


class TestSynthesizedSegment:
    """Tests for the SynthesizedSegment dataclass."""

    def test_valid_synthesized_segment(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello")
        synth = SynthesizedSegment(
            segment=seg,
            audio_path=Path("/tmp/test.wav"),
            audio_duration_ms=950,
            sample_rate=44100,
            bit_depth=16,
        )
        assert synth.segment == seg
        assert synth.audio_path == Path("/tmp/test.wav")
        assert synth.audio_duration_ms == 950
        assert synth.sample_rate == 44100
        assert synth.bit_depth == 16

    def test_valid_bit_depth_24(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello")
        synth = SynthesizedSegment(
            segment=seg,
            audio_path=Path("/tmp/test.wav"),
            audio_duration_ms=950,
            sample_rate=22050,
            bit_depth=24,
        )
        assert synth.bit_depth == 24

    def test_validation_invalid_bit_depth(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello")
        with pytest.raises(ValueError, match="bit_depth"):
            SynthesizedSegment(
                segment=seg,
                audio_path=Path("/tmp/test.wav"),
                audio_duration_ms=950,
                sample_rate=44100,
                bit_depth=8,
            )

    def test_validation_negative_audio_duration(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello")
        with pytest.raises(ValueError, match="audio_duration_ms"):
            SynthesizedSegment(
                segment=seg,
                audio_path=Path("/tmp/test.wav"),
                audio_duration_ms=-100,
                sample_rate=44100,
                bit_depth=16,
            )

    def test_validation_zero_audio_duration(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello")
        with pytest.raises(ValueError, match="audio_duration_ms"):
            SynthesizedSegment(
                segment=seg,
                audio_path=Path("/tmp/test.wav"),
                audio_duration_ms=0,
                sample_rate=44100,
                bit_depth=16,
            )

    def test_validation_negative_sample_rate(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello")
        with pytest.raises(ValueError, match="sample_rate"):
            SynthesizedSegment(
                segment=seg,
                audio_path=Path("/tmp/test.wav"),
                audio_duration_ms=950,
                sample_rate=-1,
                bit_depth=16,
            )

    def test_validation_zero_sample_rate(self):
        seg = Segment(id="seg_001", start_ms=0, end_ms=1000, text="Hello")
        with pytest.raises(ValueError, match="sample_rate"):
            SynthesizedSegment(
                segment=seg,
                audio_path=Path("/tmp/test.wav"),
                audio_duration_ms=950,
                sample_rate=0,
                bit_depth=16,
            )


class TestModelReExports:
    """Tests that models are properly re-exported from __init__."""

    def test_imports_from_models_package(self):
        from dubbing.models import Segment, SynthesizedSegment, TranscriptionResult

        assert Segment is not None
        assert TranscriptionResult is not None
        assert SynthesizedSegment is not None

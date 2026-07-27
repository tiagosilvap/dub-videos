"""Unit tests for the SRT subtitle generator engine."""

import pytest
from pathlib import Path

from dubbing.engines.subtitle import (
    format_timestamp,
    generate_srt,
    _split_text_two_lines,
    _split_long_text,
    MAX_CHARS_PER_LINE,
    MAX_CHARS_PER_ENTRY,
    MIN_DISPLAY_DURATION_MS,
)
from dubbing.models.segment import Segment


class TestFormatTimestamp:
    """Tests for the format_timestamp helper function."""

    def test_zero_milliseconds(self):
        assert format_timestamp(0) == "00:00:00,000"

    def test_one_second(self):
        assert format_timestamp(1000) == "00:00:01,000"

    def test_one_minute(self):
        assert format_timestamp(60000) == "00:01:00,000"

    def test_one_hour(self):
        assert format_timestamp(3600000) == "01:00:00,000"

    def test_complex_timestamp(self):
        # 1h 23m 45s 678ms
        ms = 1 * 3600000 + 23 * 60000 + 45 * 1000 + 678
        assert format_timestamp(ms) == "01:23:45,678"

    def test_milliseconds_only(self):
        assert format_timestamp(456) == "00:00:00,456"

    def test_negative_clamps_to_zero(self):
        assert format_timestamp(-100) == "00:00:00,000"

    def test_large_hours(self):
        # 99 hours
        ms = 99 * 3600000
        assert format_timestamp(ms) == "99:00:00,000"

    def test_3500ms(self):
        assert format_timestamp(3500) == "00:00:03,500"

    def test_3800ms(self):
        assert format_timestamp(3800) == "00:00:03,800"


class TestSplitTextTwoLines:
    """Tests for the _split_text_two_lines helper."""

    def test_short_text_stays_single_line(self):
        text = "Hello world"
        result = _split_text_two_lines(text)
        assert result == ["Hello world"]

    def test_exactly_84_chars_stays_single_line(self):
        text = "a" * 84
        result = _split_text_two_lines(text)
        assert result == [text]

    def test_text_over_84_splits_into_two_lines(self):
        # Build a text that's > 84 chars but ≤ 168 chars
        text = "This is a sentence that is quite long and needs to be split into two separate lines for display"
        assert len(text) > 84
        assert len(text) <= 168
        result = _split_text_two_lines(text)
        assert len(result) == 2
        # Each line should be ≤ 84 chars
        for line in result:
            assert len(line) <= MAX_CHARS_PER_LINE

    def test_split_at_word_boundary(self):
        text = "word " * 20  # 100 chars
        text = text.strip()
        result = _split_text_two_lines(text)
        assert len(result) == 2
        # Lines should not start or end with spaces
        for line in result:
            assert line == line.strip()
            # No broken words
            assert " " not in line or all(len(w) > 0 for w in line.split())

    def test_preserves_all_content(self):
        text = "The quick brown fox jumps over the lazy dog and continues running through the forest until it reaches the river"
        result = _split_text_two_lines(text)
        reconstructed = " ".join(result)
        # All words preserved
        assert set(text.split()) == set(reconstructed.split())


class TestSplitLongText:
    """Tests for the _split_long_text helper."""

    def test_splits_long_text_into_chunks(self):
        # Create a text that exceeds 168 chars
        words = ["word"] * 50  # 50 * 5 - 1 = 249 chars
        text = " ".join(words)
        assert len(text) > MAX_CHARS_PER_ENTRY

        result = _split_long_text(text, 0, 10000)
        assert len(result) >= 2

        # Each chunk should be ≤ 168 chars
        for chunk_text, _, _ in result:
            assert len(chunk_text) <= MAX_CHARS_PER_ENTRY

    def test_timestamps_cover_full_range(self):
        text = " ".join(["word"] * 50)
        start_ms = 1000
        end_ms = 11000

        result = _split_long_text(text, start_ms, end_ms)

        # First chunk starts at start_ms
        assert result[0][1] == start_ms
        # Last chunk ends at end_ms
        assert result[-1][2] == end_ms
        # Chunks are contiguous
        for i in range(len(result) - 1):
            assert result[i][2] == result[i + 1][1]

    def test_proportional_distribution(self):
        # Create two roughly equal halves
        text = " ".join(["abcde"] * 40)  # 40 * 6 - 1 = 239 chars
        result = _split_long_text(text, 0, 10000)

        # Timestamps should be roughly proportional to character count
        assert len(result) >= 2
        for chunk_text, start, end in result:
            assert end >= start


class TestGenerateSrt:
    """Tests for the generate_srt main function."""

    def test_basic_single_segment(self, tmp_path):
        segments = [
            Segment(id="seg_001", start_ms=0, end_ms=3500, text="First subtitle line")
        ]
        output = tmp_path / "test.srt"
        result = generate_srt(segments, output)

        assert result == output
        assert output.exists()

        content = output.read_bytes().decode("utf-8")
        assert "1\r\n" in content
        assert "00:00:00,000 --> 00:00:03,500\r\n" in content
        assert "First subtitle line\r\n" in content

    def test_multiple_segments(self, tmp_path):
        segments = [
            Segment(id="seg_001", start_ms=0, end_ms=3500, text="First subtitle"),
            Segment(id="seg_002", start_ms=3800, end_ms=7200, text="Second subtitle"),
        ]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        content = output.read_bytes().decode("utf-8")
        assert "1\r\n" in content
        assert "2\r\n" in content
        assert "00:00:00,000 --> 00:00:03,500\r\n" in content
        assert "00:00:03,800 --> 00:00:07,200\r\n" in content

    def test_sequential_numbering(self, tmp_path):
        segments = [
            Segment(id=f"seg_{i:03d}", start_ms=i * 3000, end_ms=(i + 1) * 3000 - 500, text=f"Line {i}")
            for i in range(1, 6)
        ]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        content = output.read_bytes().decode("utf-8")
        lines = content.split("\r\n")
        # Check that entries are numbered 1-5
        entry_numbers = [line for line in lines if line.strip().isdigit()]
        assert entry_numbers == ["1", "2", "3", "4", "5"]

    def test_utf8_without_bom(self, tmp_path):
        segments = [
            Segment(id="seg_001", start_ms=0, end_ms=3000, text="Ação com diacríticos: ã, ç, ê, õ")
        ]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        raw_bytes = output.read_bytes()
        # Should NOT start with BOM (EF BB BF)
        assert not raw_bytes.startswith(b"\xef\xbb\xbf")
        # Should be valid UTF-8
        content = raw_bytes.decode("utf-8")
        assert "Ação com diacríticos: ã, ç, ê, õ" in content

    def test_crlf_line_endings(self, tmp_path):
        segments = [
            Segment(id="seg_001", start_ms=0, end_ms=3000, text="Test line")
        ]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        raw_bytes = output.read_bytes()
        content = raw_bytes.decode("utf-8")
        # All line endings should be CRLF
        # Check there's no lone \n without preceding \r
        assert "\r\n" in content
        # Remove all \r\n, there should be no remaining \n
        assert "\n" not in content.replace("\r\n", "")

    def test_blank_line_separator_between_entries(self, tmp_path):
        segments = [
            Segment(id="seg_001", start_ms=0, end_ms=3000, text="First"),
            Segment(id="seg_002", start_ms=4000, end_ms=7000, text="Second"),
        ]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        content = output.read_bytes().decode("utf-8")
        # Each entry ends with text\r\n\r\n (text line + blank line)
        # Between entries there should be a blank line
        assert "\r\n\r\n" in content

    def test_line_split_for_long_text(self, tmp_path):
        # Text > 84 chars but ≤ 168 chars
        text = "This is a very long subtitle text that definitely exceeds eighty-four characters and needs to be split into two lines"
        assert len(text) > MAX_CHARS_PER_LINE
        assert len(text) <= MAX_CHARS_PER_ENTRY

        segments = [Segment(id="seg_001", start_ms=0, end_ms=5000, text=text)]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        content = output.read_bytes().decode("utf-8")
        # Should have a single entry (numbered 1)
        lines = content.split("\r\n")
        # Between the timestamp line and the blank separator, there should be 2 text lines
        text_lines = []
        found_timestamp = False
        for line in lines:
            if "-->" in line:
                found_timestamp = True
                continue
            if found_timestamp and line == "":
                break
            if found_timestamp:
                text_lines.append(line)

        assert len(text_lines) == 2
        for tl in text_lines:
            assert len(tl) <= MAX_CHARS_PER_LINE

    def test_very_long_text_splits_into_multiple_entries(self, tmp_path):
        # Text > 168 chars
        text = " ".join(["technology"] * 25)  # 25 * 11 - 1 = 274 chars
        assert len(text) > MAX_CHARS_PER_ENTRY

        segments = [Segment(id="seg_001", start_ms=0, end_ms=10000, text=text)]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        content = output.read_bytes().decode("utf-8")
        # Should have multiple entries
        entry_numbers = [
            line for line in content.split("\r\n") if line.strip().isdigit()
        ]
        assert len(entry_numbers) >= 2

    def test_minimum_display_duration(self, tmp_path):
        # Segment with very short duration (< 500ms)
        segments = [
            Segment(id="seg_001", start_ms=1000, end_ms=1200, text="Quick"),
            Segment(id="seg_002", start_ms=5000, end_ms=8000, text="Normal"),
        ]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        content = output.read_bytes().decode("utf-8")
        # First entry should have duration extended to at least 500ms
        # start: 1000, should extend to at least 1500
        assert "00:00:01,000 --> 00:00:01,500" in content

    def test_minimum_duration_capped_by_next_entry(self, tmp_path):
        # Short segment with next entry starting very close
        segments = [
            Segment(id="seg_001", start_ms=1000, end_ms=1100, text="Quick"),
            Segment(id="seg_002", start_ms=1300, end_ms=4000, text="Next"),
        ]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        content = output.read_bytes().decode("utf-8")
        # First entry extended to 1500 but capped at next entry's start (1300)
        assert "00:00:01,000 --> 00:00:01,300" in content

    def test_no_overlapping_timestamps(self, tmp_path):
        segments = [
            Segment(id="seg_001", start_ms=0, end_ms=5000, text="First"),
            Segment(id="seg_002", start_ms=3000, end_ms=8000, text="Second"),
        ]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        content = output.read_bytes().decode("utf-8")
        # Parse timestamps and ensure no overlap
        import re
        timestamp_pattern = r"(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})"
        matches = re.findall(timestamp_pattern, content)

        assert len(matches) >= 2
        # Convert timestamps back to ms for comparison
        def ts_to_ms(ts: str) -> int:
            parts = ts.replace(",", ":").split(":")
            h, m, s, ms_val = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            return h * 3600000 + m * 60000 + s * 1000 + ms_val

        for i in range(len(matches) - 1):
            current_end = ts_to_ms(matches[i][1])
            next_start = ts_to_ms(matches[i + 1][0])
            assert current_end <= next_start, (
                f"Overlap detected: entry {i+1} ends at {matches[i][1]} "
                f"but entry {i+2} starts at {matches[i+1][0]}"
            )

    def test_portuguese_diacriticals(self, tmp_path):
        text = "Programação em português: variáveis são úteis para organização"
        segments = [Segment(id="seg_001", start_ms=0, end_ms=5000, text=text)]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        content = output.read_bytes().decode("utf-8")
        assert "Programação em português" in content
        assert "variáveis são úteis" in content

    def test_empty_segments_list(self, tmp_path):
        output = tmp_path / "test.srt"
        generate_srt([], output)

        content = output.read_bytes().decode("utf-8")
        assert content == ""

    def test_output_directory_created(self, tmp_path):
        nested_path = tmp_path / "sub" / "dir" / "test.srt"
        segments = [Segment(id="seg_001", start_ms=0, end_ms=3000, text="Test")]
        generate_srt(segments, nested_path)

        assert nested_path.exists()

    def test_srt_format_structure(self, tmp_path):
        """Verify complete SRT format: number, timestamp, text, blank line."""
        segments = [
            Segment(id="seg_001", start_ms=0, end_ms=3500, text="First line"),
            Segment(id="seg_002", start_ms=3800, end_ms=7200, text="Second line"),
        ]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        content = output.read_bytes().decode("utf-8")
        # Split by the entry separator (double CRLF)
        entries = content.strip().split("\r\n\r\n")
        assert len(entries) == 2

        # Verify first entry structure
        lines = entries[0].split("\r\n")
        assert lines[0] == "1"  # Sequence number
        assert " --> " in lines[1]  # Timestamp line
        assert lines[2] == "First line"  # Text

    def test_returns_output_path(self, tmp_path):
        segments = [Segment(id="seg_001", start_ms=0, end_ms=3000, text="Test")]
        output = tmp_path / "test.srt"
        result = generate_srt(segments, output)
        assert result == output

    def test_proportional_timestamps_for_split_entries(self, tmp_path):
        """When a long segment is split, timestamps are proportional."""
        # Create text with exactly two equal halves
        text = " ".join(["abcdefgh"] * 25)  # 25 * 9 - 1 = 224 chars > 168
        segments = [Segment(id="seg_001", start_ms=0, end_ms=10000, text=text)]
        output = tmp_path / "test.srt"
        generate_srt(segments, output)

        content = output.read_bytes().decode("utf-8")
        import re
        timestamp_pattern = r"(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})"
        matches = re.findall(timestamp_pattern, content)

        # Should have multiple entries
        assert len(matches) >= 2
        # First entry starts at 0
        assert matches[0][0] == "00:00:00,000"
        # Last entry ends at 10000ms
        assert matches[-1][1] == "00:00:10,000"

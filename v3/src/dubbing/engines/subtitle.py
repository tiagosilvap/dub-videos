"""SRT subtitle generator engine.

Generates SRT subtitle files from translated segments with proper formatting,
line length constraints, and timing alignment.
"""

from pathlib import Path

from dubbing.models.segment import Segment


# SRT formatting constants
MAX_CHARS_PER_LINE = 84
MAX_LINES_PER_ENTRY = 2
MAX_CHARS_PER_ENTRY = MAX_CHARS_PER_LINE * MAX_LINES_PER_ENTRY  # 168
MIN_DISPLAY_DURATION_MS = 500
CRLF = "\r\n"


def format_timestamp(ms: int) -> str:
    """Format milliseconds as SRT timestamp HH:MM:SS,mmm.

    Args:
        ms: Time in milliseconds (non-negative).

    Returns:
        Formatted timestamp string like "00:01:23,456".
    """
    if ms < 0:
        ms = 0

    total_seconds, milliseconds = divmod(ms, 1000)
    total_minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(total_minutes, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def _split_text_two_lines(text: str) -> list[str]:
    """Split text into at most 2 lines at word boundaries near the midpoint.

    The text must be ≤ 168 chars. If ≤ 84 chars, returns a single line.
    Otherwise splits into 2 lines at the word boundary nearest the midpoint.

    Args:
        text: Text to split (assumed ≤ 168 chars).

    Returns:
        List of 1 or 2 lines.
    """
    if len(text) <= MAX_CHARS_PER_LINE:
        return [text]

    # Find word boundary nearest to midpoint
    midpoint = len(text) // 2
    words = text.split()

    # Build the first line by adding words until we exceed midpoint
    best_split_pos = 0
    current_pos = 0

    for i, word in enumerate(words):
        if i == 0:
            next_pos = len(word)
        else:
            next_pos = current_pos + 1 + len(word)  # +1 for space

        if next_pos > MAX_CHARS_PER_LINE:
            # Can't add more to first line
            break

        current_pos = next_pos
        # Track the best split point closest to midpoint
        if current_pos <= midpoint or best_split_pos == 0:
            best_split_pos = current_pos

    # If best_split_pos is 0 or equals the whole text, just split at midpoint word boundary
    if best_split_pos == 0 or best_split_pos >= len(text):
        best_split_pos = midpoint

    line1 = text[:best_split_pos].rstrip()
    line2 = text[best_split_pos:].lstrip()

    # Ensure line2 is also within limit; if not, truncate at word boundary
    if len(line2) > MAX_CHARS_PER_LINE:
        words_line2 = line2.split()
        trimmed = []
        length = 0
        for word in words_line2:
            new_length = length + (1 if trimmed else 0) + len(word)
            if new_length > MAX_CHARS_PER_LINE:
                break
            trimmed.append(word)
            length = new_length
        line2 = " ".join(trimmed)

    if line1 and line2:
        return [line1, line2]
    elif line1:
        return [line1]
    else:
        return [line2]


def _split_long_text(text: str, start_ms: int, end_ms: int) -> list[tuple[str, int, int]]:
    """Split text exceeding 168 chars into multiple entries with proportional timestamps.

    Each resulting entry will be ≤ 168 chars (suitable for 2-line display).
    Timestamps are distributed proportionally based on character count.

    Args:
        text: Long text to split (> 168 chars).
        start_ms: Segment start time in milliseconds.
        end_ms: Segment end time in milliseconds.

    Returns:
        List of (text_chunk, chunk_start_ms, chunk_end_ms) tuples.
    """
    words = text.split()
    chunks: list[str] = []
    current_chunk_words: list[str] = []
    current_length = 0

    for word in words:
        # Calculate length if we add this word
        new_length = current_length + (1 if current_chunk_words else 0) + len(word)

        if new_length > MAX_CHARS_PER_ENTRY and current_chunk_words:
            # Start a new chunk
            chunks.append(" ".join(current_chunk_words))
            current_chunk_words = [word]
            current_length = len(word)
        else:
            current_chunk_words.append(word)
            current_length = new_length

    # Add remaining words
    if current_chunk_words:
        chunks.append(" ".join(current_chunk_words))

    # Distribute timestamps proportionally based on character count
    total_chars = sum(len(chunk) for chunk in chunks)
    duration_ms = end_ms - start_ms

    result: list[tuple[str, int, int]] = []
    current_start = start_ms

    for i, chunk in enumerate(chunks):
        if i == len(chunks) - 1:
            # Last chunk gets remaining time
            chunk_end = end_ms
        else:
            # Proportional duration based on character count
            proportion = len(chunk) / total_chars
            chunk_duration = int(duration_ms * proportion)
            chunk_end = current_start + chunk_duration

        result.append((chunk, current_start, chunk_end))
        current_start = chunk_end

    return result


def _apply_minimum_duration(
    entries: list[tuple[list[str], int, int]],
) -> list[tuple[list[str], int, int]]:
    """Ensure all entries have at least MIN_DISPLAY_DURATION_MS duration.

    If extending an entry's end time would overlap the next entry,
    cap it at the next entry's start time.

    Args:
        entries: List of (lines, start_ms, end_ms) tuples.

    Returns:
        Adjusted list with minimum durations applied.
    """
    result: list[tuple[list[str], int, int]] = []

    for i, (lines, start_ms, end_ms) in enumerate(entries):
        duration = end_ms - start_ms

        if duration < MIN_DISPLAY_DURATION_MS:
            new_end = start_ms + MIN_DISPLAY_DURATION_MS

            # Check if extending would overlap next entry
            if i + 1 < len(entries):
                next_start = entries[i + 1][1]
                if new_end > next_start:
                    new_end = next_start

            end_ms = new_end

        result.append((lines, start_ms, end_ms))

    return result


def _ensure_no_overlap(
    entries: list[tuple[list[str], int, int]],
) -> list[tuple[list[str], int, int]]:
    """Ensure no two entries have overlapping timestamp ranges.

    If an entry's end_ms exceeds the next entry's start_ms, cap it.

    Args:
        entries: List of (lines, start_ms, end_ms) tuples.

    Returns:
        Adjusted list with no overlapping timestamps.
    """
    result: list[tuple[list[str], int, int]] = []

    for i, (lines, start_ms, end_ms) in enumerate(entries):
        if i + 1 < len(entries):
            next_start = entries[i + 1][1]
            if end_ms > next_start:
                end_ms = next_start

        result.append((lines, start_ms, end_ms))

    return result


def generate_srt(segments: list[Segment], output_path: Path) -> Path:
    """Generate an SRT subtitle file from translated segments.

    Produces a properly formatted SRT file with:
    - Timestamps in HH:MM:SS,mmm format
    - Lines ≤ 84 characters, max 2 lines per entry
    - Long segments split into multiple entries with proportional timestamps
    - Sequential numbering from 1
    - UTF-8 without BOM, CRLF line endings
    - Minimum 500ms display duration
    - No overlapping timestamps

    Args:
        segments: List of Segment objects with start_ms, end_ms, and text.
        output_path: Path where the SRT file should be written.

    Returns:
        Path to the generated SRT file.
    """
    # Build raw entries: (lines, start_ms, end_ms)
    raw_entries: list[tuple[list[str], int, int]] = []

    for segment in segments:
        text = segment.text.strip()

        if len(text) > MAX_CHARS_PER_ENTRY:
            # Split into multiple entries with proportional timestamps
            chunks = _split_long_text(text, segment.start_ms, segment.end_ms)
            for chunk_text, chunk_start, chunk_end in chunks:
                lines = _split_text_two_lines(chunk_text)
                raw_entries.append((lines, chunk_start, chunk_end))
        else:
            # Single entry (1 or 2 lines)
            lines = _split_text_two_lines(text)
            raw_entries.append((lines, segment.start_ms, segment.end_ms))

    # Apply minimum display duration
    entries = _apply_minimum_duration(raw_entries)

    # Ensure no overlapping timestamps
    entries = _ensure_no_overlap(entries)

    # Build SRT content with CRLF line endings
    srt_parts: list[str] = []

    for index, (lines, start_ms, end_ms) in enumerate(entries, start=1):
        # Sequence number
        srt_parts.append(str(index))
        srt_parts.append(CRLF)

        # Timestamp line
        start_ts = format_timestamp(start_ms)
        end_ts = format_timestamp(end_ms)
        srt_parts.append(f"{start_ts} --> {end_ts}")
        srt_parts.append(CRLF)

        # Text lines
        for line in lines:
            srt_parts.append(line)
            srt_parts.append(CRLF)

        # Blank line separator between entries
        srt_parts.append(CRLF)

    srt_content = "".join(srt_parts)

    # Write file as UTF-8 without BOM
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(srt_content.encode("utf-8"))

    return output_path

"""Section-aware sliding-window text chunker preserving character offsets."""

from __future__ import annotations

import re

from knowledge_pipeline.cleaners import compute_sha256
from knowledge_pipeline.models import TextChunk

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_WORD_SPAN_RE = re.compile(r"\S+")


def _split_into_sections(text: str) -> list[tuple[str | None, int, int]]:
    """Split text into (section_heading, start_char, end_char) slices."""
    lines = text.splitlines(keepends=True)
    sections: list[tuple[str | None, int, int]] = []

    current_heading: str | None = None
    section_start = 0
    cursor = 0

    for line in lines:
        stripped = line.strip()
        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            if cursor > section_start and text[section_start:cursor].strip():
                sections.append((current_heading, section_start, cursor))
            current_heading = heading_match.group(2).strip()
            section_start = cursor
        cursor += len(line)

    if cursor > section_start and text[section_start:cursor].strip():
        sections.append((current_heading, section_start, cursor))

    return sections or [(None, 0, len(text))]


def chunk_text(
    text: str,
    *,
    chunk_size_words: int = 180,
    chunk_overlap_words: int = 35,
    respect_sections: bool = True,
) -> list[TextChunk]:
    """Split cleaned text into overlapping chunks with exact provenance offsets.

    Every returned chunk guarantees:
    - Non-empty stripped content
    - Exact `start_char` / `end_char` slice positions inside `text`
    - `end_char > start_char`
    - Deterministic `content_hash` (SHA-256)
    """
    if chunk_size_words < 10:
        raise ValueError("chunk_size_words must be >= 10")
    if chunk_overlap_words < 0 or chunk_overlap_words >= chunk_size_words:
        raise ValueError("chunk_overlap_words must be >= 0 and < chunk_size_words")
    if not text or not text.strip():
        return []

    sections = _split_into_sections(text) if respect_sections else [(None, 0, len(text))]
    step = chunk_size_words - chunk_overlap_words
    chunks: list[TextChunk] = []

    for heading, sec_start, sec_end in sections:
        sec_text = text[sec_start:sec_end]
        word_spans = [(m.start(), m.end()) for m in _WORD_SPAN_RE.finditer(sec_text)]
        if not word_spans:
            continue

        # Avoid emitting heading-only chunks when no body content follows.
        if heading and len(word_spans) <= len(heading.split()) + 1 and len(sections) > 1:
            continue

        idx = 0
        total_words = len(word_spans)
        while idx < total_words:
            window_end = min(idx + chunk_size_words, total_words)
            rel_start = word_spans[idx][0]
            rel_end = word_spans[window_end - 1][1]
            abs_start = sec_start + rel_start
            abs_end = sec_start + rel_end
            content = text[abs_start:abs_end].strip()

            if content:
                # Re-align offsets if leading/trailing whitespace was stripped.
                offset_in_slice = text[abs_start:abs_end].find(content)
                abs_start += offset_in_slice
                abs_end = abs_start + len(content)
                chunks.append(
                    TextChunk(
                        chunk_index=len(chunks),
                        content=content,
                        content_hash=compute_sha256(content),
                        start_char=abs_start,
                        end_char=abs_end,
                        word_count=window_end - idx,
                        section_heading=heading,
                        metadata={
                            "section_heading": heading,
                            "word_start": idx,
                            "word_end": window_end,
                        },
                    )
                )

            if window_end == total_words:
                break
            idx += step

    return chunks

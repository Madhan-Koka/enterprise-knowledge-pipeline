"""Unit tests for section-aware sliding-window text chunking."""

from __future__ import annotations

import unittest

from knowledge_pipeline.chunkers import chunk_text


class TestChunkers(unittest.TestCase):
    def test_preserves_section_headings_and_exact_offsets(self) -> None:
        text = (
            "# Overview\n"
            "Enterprise pipelines ingest documents reliably.\n\n"
            "## Retention\n"
            "Operational audit logs are retained for eighteen months with strict access controls."
        )
        chunks = chunk_text(text, chunk_size_words=40, chunk_overlap_words=10)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].section_heading, "Overview")
        self.assertEqual(chunks[1].section_heading, "Retention")
        for idx, ch in enumerate(chunks):
            self.assertEqual(ch.chunk_index, idx)
            self.assertGreater(ch.end_char, ch.start_char)
            self.assertEqual(text[ch.start_char : ch.end_char], ch.content)
            self.assertEqual(len(ch.content_hash), 64)

    def test_sliding_window_overlap(self) -> None:
        words = [f"token{i}" for i in range(60)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size_words=25, chunk_overlap_words=5, respect_sections=False)
        self.assertEqual(len(chunks), 3)
        # Chunk 0 ends at token24; chunk 1 starts at token20 (overlap of 5 words).
        self.assertTrue(chunks[0].content.endswith("token24"))
        self.assertTrue(chunks[1].content.startswith("token20"))
        for ch in chunks:
            self.assertEqual(text[ch.start_char : ch.end_char], ch.content)

    def test_invalid_chunk_params_raise(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("some text", chunk_size_words=5, chunk_overlap_words=1)
        with self.assertRaises(ValueError):
            chunk_text("some text", chunk_size_words=20, chunk_overlap_words=20)


if __name__ == "__main__":
    unittest.main()

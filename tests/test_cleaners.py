"""Unit tests for text normalization, PII redaction, and hashing."""

from __future__ import annotations

import unittest

from knowledge_pipeline.cleaners import clean_document_text, compute_sha256, normalize_text


class TestCleaners(unittest.TestCase):
    def test_normalize_unicode_and_control_chars(self) -> None:
        raw = "Hello\u200b   world\x00!\r\n\r\n\r\n\r\nﬁle   name\t\there"
        cleaned = normalize_text(raw)
        self.assertEqual(cleaned, "Hello world!\n\nfile name here")

    def test_pii_redaction_counts_and_placeholders(self) -> None:
        raw = "Contact ops@example.com or +1-415-555-0199. SSN: 123-45-6789."
        cleaned = clean_document_text(raw, redact_pii=True)
        self.assertTrue(cleaned.pii_redacted)
        self.assertEqual(cleaned.redaction_counts, {"email": 1, "ssn": 1, "phone": 1})
        self.assertNotIn("ops@example.com", cleaned.text)
        self.assertNotIn("123-45-6789", cleaned.text)
        self.assertIn("[REDACTED_EMAIL]", cleaned.text)
        self.assertIn("[REDACTED_PHONE]", cleaned.text)
        self.assertIn("[REDACTED_SSN]", cleaned.text)

    def test_disable_pii_redaction(self) -> None:
        raw = "Email admin@example.com for access."
        cleaned = clean_document_text(raw, redact_pii=False)
        self.assertFalse(cleaned.pii_redacted)
        self.assertIn("admin@example.com", cleaned.text)

    def test_sha256_is_deterministic_and_64_hex_chars(self) -> None:
        digest_a = compute_sha256("identical content")
        digest_b = compute_sha256("identical content")
        self.assertEqual(digest_a, digest_b)
        self.assertEqual(len(digest_a), 64)
        self.assertNotEqual(digest_a, compute_sha256("different content"))

    def test_empty_after_cleaning_raises(self) -> None:
        with self.assertRaises(ValueError):
            clean_document_text("   \x00\u200b\n\n  ")


if __name__ == "__main__":
    unittest.main()

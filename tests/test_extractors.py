"""Unit tests for multi-format document extractors."""

from __future__ import annotations

import io
import json
import unittest

from docx import Document as DocxDocument

from knowledge_pipeline.extractors import (
    UnsupportedFormatError,
    extract_from_bytes,
    is_supported_file,
)


class TestExtractors(unittest.TestCase):
    def test_supported_extensions(self) -> None:
        self.assertTrue(is_supported_file("guide.md"))
        self.assertTrue(is_supported_file("policy.PDF"))
        self.assertFalse(is_supported_file("archive.exe"))
        self.assertFalse(is_supported_file("README"))

    def test_markdown_extracts_h1_title(self) -> None:
        raw = b"# Security Policy\n\n## Access\nUse MFA everywhere.\n"
        doc = extract_from_bytes(raw, "sec_policy.md")
        self.assertEqual(doc.title, "Security Policy")
        self.assertEqual(doc.file_extension, ".md")
        self.assertEqual(doc.mime_type, "text/markdown")
        self.assertIn("Use MFA everywhere.", doc.raw_text)

    def test_html_strips_scripts_nav_and_footer(self) -> None:
        html = (
            b"<html><head><title>API Spec</title><script>evil()</script></head>"
            b"<body><nav>Home</nav><main><h1>Auth</h1><p>Use TLS 1.3.</p></main>"
            b"<footer>Copyright</footer></body></html>"
        )
        doc = extract_from_bytes(html, "api.html")
        self.assertEqual(doc.title, "API Spec")
        self.assertIn("Use TLS 1.3.", doc.raw_text)
        self.assertNotIn("evil()", doc.raw_text)
        self.assertNotIn("Copyright", doc.raw_text)

    def test_json_flattens_records(self) -> None:
        payload = json.dumps([{"service_name": "billing", "sla": "99.9%"}]).encode("utf-8")
        doc = extract_from_bytes(payload, "services.json")
        self.assertEqual(doc.metadata["record_count"], 1)
        self.assertIn("## billing", doc.raw_text)
        self.assertIn("sla: 99.9%", doc.raw_text)

    def test_csv_formats_rows_and_metadata(self) -> None:
        csv_bytes = b"service,latency_ms\napi,42\netl,120\n"
        doc = extract_from_bytes(csv_bytes, "metrics.csv")
        self.assertEqual(doc.metadata["row_count"], 2)
        self.assertEqual(doc.metadata["columns"], ["service", "latency_ms"])
        self.assertIn("service: api; latency_ms: 42", doc.raw_text)

    def test_docx_extraction(self) -> None:
        docx = DocxDocument()
        docx.core_properties.title = "Runbook DOCX"
        docx.add_heading("Failover", level=1)
        docx.add_paragraph("Promote the replica within 60 seconds.")
        buf = io.BytesIO()
        docx.save(buf)

        doc = extract_from_bytes(buf.getvalue(), "runbook.docx")
        self.assertEqual(doc.title, "Runbook DOCX")
        self.assertIn("Promote the replica within 60 seconds.", doc.raw_text)

    def test_unsupported_format_raises(self) -> None:
        with self.assertRaises(UnsupportedFormatError):
            extract_from_bytes(b"binary", "malware.bin")


if __name__ == "__main__":
    unittest.main()

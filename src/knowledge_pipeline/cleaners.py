"""Text normalization, PII redaction, and deterministic hashing transformations."""

from __future__ import annotations

import hashlib
import re
import unicodedata

from knowledge_pipeline.models import CleanedDocument

# Control characters except tab, LF, CR.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_WORD_RE = re.compile(r"\S+")

# Conservative PII patterns for enterprise compliance redaction.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)")


def compute_sha256(text: str) -> str:
    """Compute a lowercase 64-character SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def redact_pii_text(text: str) -> tuple[str, dict[str, int]]:
    """Replace emails, SSNs, and phone numbers with typed placeholders."""
    counts: dict[str, int] = {}

    text, email_count = _EMAIL_RE.subn("[REDACTED_EMAIL]", text)
    if email_count:
        counts["email"] = email_count

    text, ssn_count = _SSN_RE.subn("[REDACTED_SSN]", text)
    if ssn_count:
        counts["ssn"] = ssn_count

    text, phone_count = _PHONE_RE.subn("[REDACTED_PHONE]", text)
    if phone_count:
        counts["phone"] = phone_count

    return text, counts


def normalize_text(raw_text: str) -> str:
    """Normalize Unicode, strip control chars, and standardize line breaks/spaces."""
    if not raw_text:
        return ""

    # NFKC turns compatibility glyphs (e.g. ligatures, full-width chars) into canonical forms.
    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _CONTROL_CHARS_RE.sub("", text)

    cleaned_lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(cleaned_lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def clean_document_text(raw_text: str, *, redact_pii: bool = True) -> CleanedDocument:
    """Run the full cleaning stage and return normalized text plus SHA-256 hash."""
    text = normalize_text(raw_text)
    redaction_counts: dict[str, int] = {}
    if redact_pii and text:
        text, redaction_counts = redact_pii_text(text)

    if not text:
        raise ValueError("Document contains no usable text after cleaning.")

    word_count = len(_WORD_RE.findall(text))
    return CleanedDocument(
        text=text,
        content_hash=compute_sha256(text),
        char_count=len(text),
        word_count=word_count,
        pii_redacted=bool(redaction_counts),
        redaction_counts=redaction_counts,
    )

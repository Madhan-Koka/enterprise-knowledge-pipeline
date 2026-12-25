"""Multi-format document extractors for unstructured enterprise sources."""

from __future__ import annotations

import csv
import io
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from knowledge_pipeline.models import ExtractedDocument

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".txt", ".md", ".markdown", ".html", ".htm", ".json", ".csv", ".pdf", ".docx"}
)

MIME_BY_EXTENSION: dict[str, str] = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
    ".json": "application/json",
    ".csv": "text/csv",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}

_MD_HEADING_RE = re.compile(r"^\s*#\s+(.+?)\s*$")


class UnsupportedFormatError(ValueError):
    """Raised when attempting to extract an unsupported file format."""


def is_supported_file(file_name: str | Path) -> bool:
    """Return True if the file extension is supported by the ETL pipeline."""
    return Path(file_name).suffix.lower() in SUPPORTED_EXTENSIONS


def _humanize_filename(file_name: str) -> str:
    stem = Path(file_name).stem.replace("_", " ").replace("-", " ").strip()
    return stem.title() if stem else "Untitled Document"


def _decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return data.decode("cp1252")
        except UnicodeDecodeError:
            return data.decode("latin-1", errors="replace")


def _extract_markdown(data: bytes, file_name: str) -> tuple[str, str, dict[str, Any]]:
    text = _decode_text(data)
    title = _humanize_filename(file_name)
    for line in text.splitlines():
        match = _MD_HEADING_RE.match(line)
        if match:
            title = match.group(1).strip()
            break
    return title, text, {"format": "markdown"}


def _extract_text(data: bytes, file_name: str) -> tuple[str, str, dict[str, Any]]:
    text = _decode_text(data)
    first_non_empty = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if 3 <= len(first_non_empty) <= 120:
        title = first_non_empty
    else:
        title = _humanize_filename(file_name)
    return title, text, {"format": "plain_text"}


def _extract_html(data: bytes, file_name: str) -> tuple[str, str, dict[str, Any]]:
    soup = BeautifulSoup(_decode_text(data), "lxml")
    title = (
        soup.title.get_text(strip=True)
        if soup.title and soup.title.get_text(strip=True)
        else _humanize_filename(file_name)
    )
    # Remove non-content boilerplate elements.
    for tag in soup(["script", "style", "noscript", "nav", "footer", "svg", "iframe"]):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    lines: list[str] = []
    for elem in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th"]):
        txt = elem.get_text(" ", strip=True)
        if not txt:
            continue
        if elem.name in {"h1", "h2", "h3", "h4"}:
            level = int(elem.name[1])
            lines.append(f"\n{'#' * level} {txt}")
        elif elem.name == "li":
            lines.append(f"- {txt}")
        else:
            lines.append(txt)

    if not lines:
        lines = [root.get_text("\n", strip=True)]
    return title, "\n".join(lines), {"format": "html"}


def _flatten_json(obj: Any, indent: int = 0) -> list[str]:
    prefix = "  " * indent
    if isinstance(obj, dict):
        lines: list[str] = []
        for key, value in obj.items():
            if isinstance(value, (dict, list)):
                lines.append(f"{prefix}{key}:")
                lines.extend(_flatten_json(value, indent + 1))
            else:
                lines.append(f"{prefix}{key}: {value}")
        return lines
    if isinstance(obj, list):
        lines = []
        for idx, item in enumerate(obj, start=1):
            if isinstance(item, dict):
                heading = (
                    item.get("service_name")
                    or item.get("name")
                    or item.get("title")
                    or f"Record {idx}"
                )
                lines.append(f"\n## {heading}")
                lines.extend(_flatten_json(item, indent))
            else:
                lines.append(f"{prefix}- {item}")
        return lines
    return [f"{prefix}{obj}"]


def _extract_json(data: bytes, file_name: str) -> tuple[str, str, dict[str, Any]]:
    payload = json.loads(_decode_text(data))
    record_count = len(payload) if isinstance(payload, list) else 1
    title = _humanize_filename(file_name)
    text = f"# {title}\n" + "\n".join(_flatten_json(payload))
    return title, text, {"format": "json", "record_count": record_count}


def _extract_csv(data: bytes, file_name: str) -> tuple[str, str, dict[str, Any]]:
    text_data = _decode_text(data)
    reader = csv.DictReader(io.StringIO(text_data))
    headers = list(reader.fieldnames or [])
    title = _humanize_filename(file_name)
    lines = [f"# {title}", f"Columns: {', '.join(headers)}"]
    row_count = 0
    for row_idx, row in enumerate(reader, start=1):
        row_count += 1
        pairs = [f"{col}: {row.get(col, '').strip()}" for col in headers if row.get(col, "").strip()]
        if pairs:
            lines.append(f"Row {row_idx}: " + "; ".join(pairs))
    return title, "\n".join(lines), {"format": "csv", "row_count": row_count, "columns": headers}


def _extract_pdf(data: bytes, file_name: str) -> tuple[str, str, dict[str, Any]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(f"\n## Page {page_num}\n{extracted}")
    pdf_meta = reader.metadata or {}
    meta_title = getattr(pdf_meta, "title", None)
    title = meta_title.strip() if isinstance(meta_title, str) and meta_title.strip() else _humanize_filename(file_name)
    return title, "\n".join(pages), {"format": "pdf", "page_count": len(reader.pages)}


def _extract_docx(data: bytes, file_name: str) -> tuple[str, str, dict[str, Any]]:
    from docx import Document as DocxDocument

    doc = DocxDocument(io.BytesIO(data))
    lines: list[str] = []
    for para in doc.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        style_name = (para.style.name if para.style else "").lower()
        if style_name.startswith("heading"):
            lines.append(f"\n## {txt}")
        else:
            lines.append(txt)
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                lines.append(" | ".join(cells))
    core_title = (doc.core_properties.title or "").strip()
    title = core_title or _humanize_filename(file_name)
    return title, "\n".join(lines), {"format": "docx", "paragraph_count": len(doc.paragraphs)}


def extract_from_bytes(
    data: bytes,
    file_name: str,
    *,
    external_key: str | None = None,
    raw_uri: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> ExtractedDocument:
    """Extract text and structured metadata from raw file bytes."""
    ext = Path(file_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Unsupported file extension '{ext or '<none>'}'. "
            f"Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    extractors = {
        ".txt": _extract_text,
        ".md": _extract_markdown,
        ".markdown": _extract_markdown,
        ".html": _extract_html,
        ".htm": _extract_html,
        ".json": _extract_json,
        ".csv": _extract_csv,
        ".pdf": _extract_pdf,
        ".docx": _extract_docx,
    }
    title, raw_text, format_meta = extractors[ext](data, file_name)
    mime_type = MIME_BY_EXTENSION.get(ext) or mimetypes.guess_type(file_name)[0] or "application/octet-stream"

    metadata = dict(format_meta)
    if extra_metadata:
        metadata.update(extra_metadata)

    return ExtractedDocument(
        external_key=external_key or file_name,
        title=title or _humanize_filename(file_name),
        file_name=Path(file_name).name,
        file_extension=ext,
        mime_type=mime_type,
        raw_text=raw_text,
        byte_size=len(data),
        raw_uri=raw_uri,
        metadata=metadata,
    )


def extract_from_file(path: str | Path, *, base_dir: str | Path | None = None) -> ExtractedDocument:
    """Extract a document from a local filesystem path."""
    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Document not found: {file_path}")

    if base_dir is not None:
        base_resolved = Path(base_dir).resolve()
        try:
            external_key = file_path.relative_to(base_resolved).as_posix()
        except ValueError:
            external_key = file_path.name
    else:
        external_key = file_path.name

    data = file_path.read_bytes()
    return extract_from_bytes(
        data,
        file_path.name,
        external_key=external_key,
        raw_uri=str(file_path),
    )

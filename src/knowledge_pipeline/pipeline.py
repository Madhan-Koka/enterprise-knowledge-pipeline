"""End-to-end ETL orchestration: Extract -> Clean -> Deduplicate -> Chunk -> Embed -> Load."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from knowledge_pipeline.chunkers import chunk_text
from knowledge_pipeline.cleaners import clean_document_text
from knowledge_pipeline.config import Settings
from knowledge_pipeline.db.base import ConflictError, KnowledgeRepository
from knowledge_pipeline.embeddings import EmbeddingProvider
from knowledge_pipeline.extractors import (
    extract_from_bytes,
    extract_from_file,
    is_supported_file,
)
from knowledge_pipeline.models import ExtractedDocument

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Coordinates ETL processing with run-level audit logging and idempotent dedup."""

    def __init__(
        self,
        repository: KnowledgeRepository,
        embedder: EmbeddingProvider,
        settings: Settings,
    ) -> None:
        self._repo = repository
        self._embedder = embedder
        self._settings = settings

    def _process_extracted(
        self,
        *,
        extracted: ExtractedDocument,
        source_id: str,
        run_id: str,
        redact_pii: bool,
        chunk_size_words: int,
        chunk_overlap_words: int,
    ) -> tuple[str, int, dict[str, Any]]:
        """Run Clean -> Dedup -> Chunk -> Embed -> Load for a single extracted document.

        Returns (outcome, chunk_count, detail) where outcome is 'processed' or 'skipped'.
        """
        cleaned = clean_document_text(extracted.raw_text, redact_pii=redact_pii)

        existing = self._repo.document_exists_by_hash(source_id, cleaned.content_hash)
        if existing is not None:
            return (
                "skipped",
                0,
                {
                    "reason": "duplicate_content_hash",
                    "existing_document_id": existing["id"],
                    "file_name": extracted.file_name,
                    "content_hash": cleaned.content_hash,
                },
            )

        chunks = chunk_text(
            cleaned.text,
            chunk_size_words=chunk_size_words,
            chunk_overlap_words=chunk_overlap_words,
        )
        if not chunks:
            raise ValueError(f"No chunks produced for '{extracted.file_name}'.")

        embeddings = self._embedder.embed_texts([c.content for c in chunks])
        try:
            saved = self._repo.save_document_with_chunks(
                source_id=source_id,
                ingestion_run_id=run_id,
                extracted=extracted,
                cleaned=cleaned,
                chunks=chunks,
                embeddings=embeddings,
                embedding_model=self._embedder.model_name,
            )
        except ConflictError:
            return (
                "skipped",
                0,
                {
                    "reason": "duplicate_content_hash",
                    "file_name": extracted.file_name,
                    "content_hash": cleaned.content_hash,
                },
            )

        return (
            "processed",
            len(chunks),
            {
                "document_id": saved["id"],
                "title": saved["title"],
                "file_name": saved["file_name"],
                "chunk_count": len(chunks),
                "pii_redacted": saved["pii_redacted"],
            },
        )

    def ingest_bytes(
        self,
        *,
        data: bytes,
        file_name: str,
        source_name: str | None = None,
        trigger_type: str = "api_upload",
        redact_pii: bool | None = None,
        chunk_size_words: int | None = None,
        chunk_overlap_words: int | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ingest a single in-memory document (used by REST upload endpoint)."""
        src_name = source_name or self._settings.default_source_name
        source = self._repo.get_or_create_source(name=src_name, source_type="api_upload")
        run = self._repo.create_ingestion_run(
            source_id=source["id"],
            trigger_type=trigger_type,
            metadata={"file_name": file_name},
        )

        effective_redact = self._settings.redact_pii if redact_pii is None else redact_pii
        effective_chunk_size = chunk_size_words or self._settings.chunk_size_words
        effective_overlap = (
            self._settings.chunk_overlap_words if chunk_overlap_words is None else chunk_overlap_words
        )

        try:
            extracted = extract_from_bytes(
                data,
                file_name,
                external_key=file_name,
                raw_uri=f"upload://{src_name}/{file_name}",
                extra_metadata=extra_metadata,
            )
            outcome, chunk_count, detail = self._process_extracted(
                extracted=extracted,
                source_id=source["id"],
                run_id=run["id"],
                redact_pii=effective_redact,
                chunk_size_words=effective_chunk_size,
                chunk_overlap_words=effective_overlap,
            )
            final_run = self._repo.finalize_ingestion_run(
                run_id=run["id"],
                status="completed",
                docs_discovered=1,
                docs_processed=1 if outcome == "processed" else 0,
                docs_skipped=1 if outcome == "skipped" else 0,
                docs_failed=0,
                chunks_created=chunk_count,
                metadata={"outcome": outcome, "detail": detail},
            )
            return final_run
        except Exception as exc:
            logger.exception("Failed ingesting uploaded file '%s'", file_name)
            return self._repo.finalize_ingestion_run(
                run_id=run["id"],
                status="failed",
                docs_discovered=1,
                docs_processed=0,
                docs_skipped=0,
                docs_failed=1,
                chunks_created=0,
                error_summary=str(exc),
            )

    def ingest_directory(
        self,
        *,
        directory_path: str | Path,
        source_name: str | None = None,
        recursive: bool = True,
        trigger_type: str = "manual",
        redact_pii: bool | None = None,
        chunk_size_words: int | None = None,
        chunk_overlap_words: int | None = None,
    ) -> dict[str, Any]:
        """Discover and ingest all supported documents under a directory."""
        root = Path(directory_path).resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {root}")

        src_name = source_name or self._settings.default_source_name
        source = self._repo.get_or_create_source(
            name=src_name,
            source_type="local_fs",
            uri_or_path=str(root),
        )
        run = self._repo.create_ingestion_run(
            source_id=source["id"],
            trigger_type=trigger_type,
            metadata={"directory_path": str(root), "recursive": recursive},
        )

        pattern = "**/*" if recursive else "*"
        files = sorted(p for p in root.glob(pattern) if p.is_file() and is_supported_file(p))

        effective_redact = self._settings.redact_pii if redact_pii is None else redact_pii
        effective_chunk_size = chunk_size_words or self._settings.chunk_size_words
        effective_overlap = (
            self._settings.chunk_overlap_words if chunk_overlap_words is None else chunk_overlap_words
        )

        processed = 0
        skipped = 0
        failed = 0
        total_chunks = 0
        errors: list[str] = []
        details: list[dict[str, Any]] = []

        for file_path in files:
            try:
                extracted = extract_from_file(file_path, base_dir=root)
                outcome, chunk_count, detail = self._process_extracted(
                    extracted=extracted,
                    source_id=source["id"],
                    run_id=run["id"],
                    redact_pii=effective_redact,
                    chunk_size_words=effective_chunk_size,
                    chunk_overlap_words=effective_overlap,
                )
                details.append({"outcome": outcome, **detail})
                if outcome == "processed":
                    processed += 1
                    total_chunks += chunk_count
                else:
                    skipped += 1
            except Exception as exc:
                failed += 1
                msg = f"{file_path.name}: {exc}"
                errors.append(msg)
                logger.warning("ETL failure for %s", msg)

        if failed == 0:
            status = "completed"
        elif processed > 0 or skipped > 0:
            status = "partial"
        else:
            status = "failed"

        return self._repo.finalize_ingestion_run(
            run_id=run["id"],
            status=status,
            docs_discovered=len(files),
            docs_processed=processed,
            docs_skipped=skipped,
            docs_failed=failed,
            chunks_created=total_chunks,
            error_summary="; ".join(errors) if errors else None,
            metadata={"documents": details},
        )

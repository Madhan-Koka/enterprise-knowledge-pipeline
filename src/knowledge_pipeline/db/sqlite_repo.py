"""Local relational SQLite + FTS5 + NumPy vector repository for zero-dep execution."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from knowledge_pipeline.db.base import ConflictError, KnowledgeRepository
from knowledge_pipeline.models import (
    CleanedDocument,
    ExtractedDocument,
    RetrievalMode,
    RetrievedChunk,
    TextChunk,
)

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

_SQLITE_DDL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sources (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    source_type TEXT NOT NULL CHECK (source_type IN ('local_fs', 'api_upload', 's3', 'sharepoint', 'confluence', 'web', 'database')),
    uri_or_path TEXT,
    owner       TEXT NOT NULL DEFAULT 'data-engineering',
    description TEXT NOT NULL DEFAULT '',
    is_active   INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    metadata    TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    id              TEXT PRIMARY KEY,
    source_id       TEXT NOT NULL REFERENCES sources(id) ON DELETE RESTRICT,
    trigger_type    TEXT NOT NULL DEFAULT 'manual' CHECK (trigger_type IN ('manual', 'api_upload', 'scheduled', 'backfill')),
    status          TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'completed', 'partial', 'failed')),
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    docs_discovered INTEGER NOT NULL DEFAULT 0 CHECK (docs_discovered >= 0),
    docs_processed  INTEGER NOT NULL DEFAULT 0 CHECK (docs_processed >= 0),
    docs_skipped    INTEGER NOT NULL DEFAULT 0 CHECK (docs_skipped >= 0),
    docs_failed     INTEGER NOT NULL DEFAULT 0 CHECK (docs_failed >= 0),
    chunks_created  INTEGER NOT NULL DEFAULT 0 CHECK (chunks_created >= 0),
    error_summary   TEXT,
    metadata        TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_ingestion_runs_source_started
    ON ingestion_runs (source_id, started_at DESC);

CREATE TABLE IF NOT EXISTS documents (
    id                TEXT PRIMARY KEY,
    source_id         TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    ingestion_run_id  TEXT REFERENCES ingestion_runs(id) ON DELETE SET NULL,
    external_key      TEXT NOT NULL,
    title             TEXT NOT NULL CHECK (length(trim(title)) > 0),
    file_name         TEXT NOT NULL,
    file_extension    TEXT NOT NULL DEFAULT '',
    mime_type         TEXT NOT NULL DEFAULT 'application/octet-stream',
    raw_uri           TEXT,
    content_hash      TEXT NOT NULL CHECK (length(content_hash) = 64),
    byte_size         INTEGER NOT NULL CHECK (byte_size >= 0),
    char_count        INTEGER NOT NULL CHECK (char_count >= 0),
    word_count        INTEGER NOT NULL CHECK (word_count >= 0),
    chunk_count       INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
    language          TEXT NOT NULL DEFAULT 'en',
    version           INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
    status            TEXT NOT NULL DEFAULT 'indexed' CHECK (status IN ('pending', 'indexed', 'failed', 'archived')),
    pii_redacted      INTEGER NOT NULL DEFAULT 0 CHECK (pii_redacted IN (0, 1)),
    metadata          TEXT NOT NULL DEFAULT '{}',
    ingested_at       TEXT NOT NULL,
    updated_at        TEXT NOT NULL,
    UNIQUE (source_id, content_hash)
);

CREATE INDEX IF NOT EXISTS idx_documents_source_status
    ON documents (source_id, status);

CREATE TABLE IF NOT EXISTS document_chunks (
    id              TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    source_id       TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL CHECK (chunk_index >= 0),
    section_heading TEXT,
    content         TEXT NOT NULL CHECK (length(trim(content)) > 0),
    content_hash    TEXT NOT NULL CHECK (length(content_hash) = 64),
    start_char      INTEGER NOT NULL CHECK (start_char >= 0),
    end_char        INTEGER NOT NULL,
    word_count      INTEGER NOT NULL CHECK (word_count > 0),
    embedding_model TEXT NOT NULL DEFAULT 'local-hashed-v1',
    embedding_blob  BLOB NOT NULL,
    embedding_dim   INTEGER NOT NULL CHECK (embedding_dim > 0),
    metadata        TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL,
    CHECK (end_char > start_char),
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_source_doc
    ON document_chunks (source_id, document_id);

CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts USING fts5(
    chunk_id UNINDEXED,
    section_heading,
    content,
    tokenize = 'porter unicode61'
);

CREATE TABLE IF NOT EXISTS query_history (
    id                  TEXT PRIMARY KEY,
    query_text          TEXT NOT NULL CHECK (length(trim(query_text)) > 0),
    retrieval_mode      TEXT NOT NULL DEFAULT 'hybrid' CHECK (retrieval_mode IN ('vector', 'keyword', 'hybrid')),
    filters             TEXT NOT NULL DEFAULT '{}',
    top_k               INTEGER NOT NULL CHECK (top_k BETWEEN 1 AND 50),
    result_count        INTEGER NOT NULL CHECK (result_count >= 0),
    top_score           REAL,
    latency_ms          REAL NOT NULL CHECK (latency_ms >= 0),
    retrieved_chunk_ids TEXT NOT NULL DEFAULT '[]',
    user_id             TEXT,
    created_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_query_history_created_at
    ON query_history (created_at DESC);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_fts_query(query_text: str) -> str:
    tokens = [t for t in _FTS_TOKEN_RE.findall(query_text) if len(t) > 1]
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


def _decode_json(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    return json.loads(raw)


def _vec_to_blob(vec: list[float]) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _blob_to_vec(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def _source_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "source_type": row["source_type"],
        "uri_or_path": row["uri_or_path"],
        "owner": row["owner"],
        "description": row["description"],
        "is_active": bool(row["is_active"]),
        "metadata": _decode_json(row["metadata"], {}),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _run_row(row: sqlite3.Row) -> dict[str, Any]:
    keys = row.keys()
    return {
        "id": row["id"],
        "source_id": row["source_id"],
        "source_name": row["source_name"] if "source_name" in keys else None,
        "trigger_type": row["trigger_type"],
        "status": row["status"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "docs_discovered": int(row["docs_discovered"]),
        "docs_processed": int(row["docs_processed"]),
        "docs_skipped": int(row["docs_skipped"]),
        "docs_failed": int(row["docs_failed"]),
        "chunks_created": int(row["chunks_created"]),
        "error_summary": row["error_summary"],
        "metadata": _decode_json(row["metadata"], {}),
    }


def _doc_row(row: sqlite3.Row) -> dict[str, Any]:
    keys = row.keys()
    return {
        "id": row["id"],
        "source_id": row["source_id"],
        "source_name": row["source_name"] if "source_name" in keys else None,
        "ingestion_run_id": row["ingestion_run_id"],
        "external_key": row["external_key"],
        "title": row["title"],
        "file_name": row["file_name"],
        "file_extension": row["file_extension"],
        "mime_type": row["mime_type"],
        "raw_uri": row["raw_uri"],
        "content_hash": row["content_hash"],
        "byte_size": int(row["byte_size"]),
        "char_count": int(row["char_count"]),
        "word_count": int(row["word_count"]),
        "chunk_count": int(row["chunk_count"]),
        "language": row["language"],
        "version": int(row["version"]),
        "status": row["status"],
        "pii_redacted": bool(row["pii_redacted"]),
        "metadata": _decode_json(row["metadata"], {}),
        "ingested_at": row["ingested_at"],
        "updated_at": row["updated_at"],
    }


def _query_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "query_text": row["query_text"],
        "retrieval_mode": row["retrieval_mode"],
        "filters": _decode_json(row["filters"], {}),
        "top_k": int(row["top_k"]),
        "result_count": int(row["result_count"]),
        "top_score": float(row["top_score"]) if row["top_score"] is not None else None,
        "latency_ms": float(row["latency_ms"]),
        "retrieved_chunk_ids": _decode_json(row["retrieved_chunk_ids"], []),
        "user_id": row["user_id"],
        "created_at": row["created_at"],
    }


class SQLiteLocalRepository(KnowledgeRepository):
    """Thread-safe local SQLite repository mirroring PostgreSQL+pgvector semantics."""

    def __init__(self, db_path: str | Path) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self._path = Path(db_path) if not self._is_memory else Path(":memory:")
        if not self._is_memory:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self._path) if not self._is_memory else ":memory:",
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if not self._is_memory:
            self._conn.execute("PRAGMA journal_mode = WAL")

    @property
    def backend_name(self) -> str:
        return "sqlite+fts5+numpy"

    def init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SQLITE_DDL)
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Sources
    # ------------------------------------------------------------------
    def create_source(
        self,
        *,
        name: str,
        source_type: str = "local_fs",
        uri_or_path: str | None = None,
        owner: str = "data-engineering",
        description: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = _now_iso()
        src_id = str(uuid.uuid4())
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO sources (id, name, source_type, uri_or_path, owner, description, metadata, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        src_id,
                        name,
                        source_type,
                        uri_or_path,
                        owner,
                        description,
                        json.dumps(metadata or {}),
                        now,
                        now,
                    ),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                self._conn.rollback()
                raise ConflictError(f"Source '{name}' already exists.") from exc
            row = self._conn.execute("SELECT * FROM sources WHERE id = ?", (src_id,)).fetchone()
        return _source_row(row)

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
        return _source_row(row) if row else None

    def get_source_by_name(self, name: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sources WHERE name = ?", (name,)).fetchone()
        return _source_row(row) if row else None

    def get_or_create_source(
        self,
        *,
        name: str,
        source_type: str = "local_fs",
        uri_or_path: str | None = None,
        owner: str = "data-engineering",
        description: str = "",
    ) -> dict[str, Any]:
        existing = self.get_source_by_name(name)
        if existing:
            return existing
        return self.create_source(
            name=name,
            source_type=source_type,
            uri_or_path=uri_or_path,
            owner=owner,
            description=description,
        )

    def list_sources(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM sources ORDER BY created_at DESC").fetchall()
        return [_source_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Ingestion runs
    # ------------------------------------------------------------------
    def create_ingestion_run(
        self,
        *,
        source_id: str,
        trigger_type: str = "manual",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        run_id = str(uuid.uuid4())
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO ingestion_runs (id, source_id, trigger_type, status, started_at, metadata)
                VALUES (?, ?, ?, 'running', ?, ?)
                """,
                (run_id, source_id, trigger_type, now, json.dumps(metadata or {})),
            )
            self._conn.commit()
            row = self._conn.execute(
                """
                SELECT r.*, s.name AS source_name
                FROM ingestion_runs r
                JOIN sources s ON s.id = r.source_id
                WHERE r.id = ?
                """,
                (run_id,),
            ).fetchone()
        return _run_row(row)

    def finalize_ingestion_run(
        self,
        *,
        run_id: str,
        status: str,
        docs_discovered: int,
        docs_processed: int,
        docs_skipped: int,
        docs_failed: int,
        chunks_created: int,
        error_summary: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = _now_iso()
        with self._lock:
            current = self._conn.execute(
                "SELECT metadata FROM ingestion_runs WHERE id = ?", (run_id,)
            ).fetchone()
            merged_meta = _decode_json(current["metadata"], {}) if current else {}
            if metadata:
                merged_meta.update(metadata)
            self._conn.execute(
                """
                UPDATE ingestion_runs
                SET status = ?, finished_at = ?, docs_discovered = ?, docs_processed = ?,
                    docs_skipped = ?, docs_failed = ?, chunks_created = ?,
                    error_summary = ?, metadata = ?
                WHERE id = ?
                """,
                (
                    status,
                    now,
                    docs_discovered,
                    docs_processed,
                    docs_skipped,
                    docs_failed,
                    chunks_created,
                    error_summary,
                    json.dumps(merged_meta),
                    run_id,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                """
                SELECT r.*, s.name AS source_name
                FROM ingestion_runs r
                JOIN sources s ON s.id = r.source_id
                WHERE r.id = ?
                """,
                (run_id,),
            ).fetchone()
        return _run_row(row)

    def get_ingestion_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT r.*, s.name AS source_name
                FROM ingestion_runs r
                JOIN sources s ON s.id = r.source_id
                WHERE r.id = ?
                """,
                (run_id,),
            ).fetchone()
        return _run_row(row) if row else None

    def list_ingestion_runs(self, *, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT r.*, s.name AS source_name
                FROM ingestion_runs r
                JOIN sources s ON s.id = r.source_id
                ORDER BY r.started_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [_run_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Documents & chunks
    # ------------------------------------------------------------------
    def document_exists_by_hash(self, source_id: str, content_hash: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT d.*, s.name AS source_name
                FROM documents d
                JOIN sources s ON s.id = d.source_id
                WHERE d.source_id = ? AND d.content_hash = ?
                """,
                (source_id, content_hash),
            ).fetchone()
        return _doc_row(row) if row else None

    def save_document_with_chunks(
        self,
        *,
        source_id: str,
        ingestion_run_id: str | None,
        extracted: ExtractedDocument,
        cleaned: CleanedDocument,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        embedding_model: str,
    ) -> dict[str, Any]:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings lengths must match")

        now = _now_iso()
        doc_id = str(uuid.uuid4())
        doc_meta = dict(extracted.metadata)
        if cleaned.redaction_counts:
            doc_meta["redaction_counts"] = cleaned.redaction_counts

        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO documents (
                        id, source_id, ingestion_run_id, external_key, title, file_name,
                        file_extension, mime_type, raw_uri, content_hash, byte_size,
                        char_count, word_count, chunk_count, language, version, status,
                        pii_redacted, metadata, ingested_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'indexed', ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        source_id,
                        ingestion_run_id,
                        extracted.external_key,
                        extracted.title,
                        extracted.file_name,
                        extracted.file_extension,
                        extracted.mime_type,
                        extracted.raw_uri,
                        cleaned.content_hash,
                        extracted.byte_size,
                        cleaned.char_count,
                        cleaned.word_count,
                        len(chunks),
                        extracted.language,
                        1 if cleaned.pii_redacted else 0,
                        json.dumps(doc_meta),
                        now,
                        now,
                    ),
                )
                for chunk, vec in zip(chunks, embeddings, strict=True):
                    chunk_id = str(uuid.uuid4())
                    self._conn.execute(
                        """
                        INSERT INTO document_chunks (
                            id, document_id, source_id, chunk_index, section_heading,
                            content, content_hash, start_char, end_char, word_count,
                            embedding_model, embedding_blob, embedding_dim, metadata, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk_id,
                            doc_id,
                            source_id,
                            chunk.chunk_index,
                            chunk.section_heading,
                            chunk.content,
                            chunk.content_hash,
                            chunk.start_char,
                            chunk.end_char,
                            chunk.word_count,
                            embedding_model,
                            _vec_to_blob(vec),
                            len(vec),
                            json.dumps(chunk.metadata),
                            now,
                        ),
                    )
                    self._conn.execute(
                        """
                        INSERT INTO document_chunks_fts (chunk_id, section_heading, content)
                        VALUES (?, ?, ?)
                        """,
                        (chunk_id, chunk.section_heading or "", chunk.content),
                    )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                self._conn.rollback()
                raise ConflictError("Duplicate document content hash for this source.") from exc

            row = self._conn.execute(
                """
                SELECT d.*, s.name AS source_name
                FROM documents d
                JOIN sources s ON s.id = d.source_id
                WHERE d.id = ?
                """,
                (doc_id,),
            ).fetchone()
        return _doc_row(row)

    def list_documents(
        self,
        *,
        source_name: str | None = None,
        status: str | None = None,
        file_extension: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if source_name:
            clauses.append("s.name = ?")
            params.append(source_name)
        if status:
            clauses.append("d.status = ?")
            params.append(status)
        if file_extension:
            clauses.append("d.file_extension = ?")
            params.append(file_extension.lower())
        where_sql = " AND ".join(clauses)

        with self._lock:
            total = int(
                self._conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM documents d JOIN sources s ON s.id = d.source_id WHERE {where_sql}",
                    params,
                ).fetchone()["cnt"]
            )
            rows = self._conn.execute(
                f"""
                SELECT d.*, s.name AS source_name
                FROM documents d
                JOIN sources s ON s.id = d.source_id
                WHERE {where_sql}
                ORDER BY d.ingested_at DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()
        return total, [_doc_row(r) for r in rows]

    def get_document(self, document_id: str, *, include_chunks: bool = False) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT d.*, s.name AS source_name
                FROM documents d
                JOIN sources s ON s.id = d.source_id
                WHERE d.id = ?
                """,
                (document_id,),
            ).fetchone()
            if not row:
                return None
            doc = _doc_row(row)
            if include_chunks:
                chunk_rows = self._conn.execute(
                    """
                    SELECT id, chunk_index, section_heading, content, content_hash,
                           start_char, end_char, word_count, embedding_model, metadata, created_at
                    FROM document_chunks
                    WHERE document_id = ?
                    ORDER BY chunk_index ASC
                    """,
                    (document_id,),
                ).fetchall()
                doc["chunks"] = [
                    {
                        "id": c["id"],
                        "chunk_index": int(c["chunk_index"]),
                        "section_heading": c["section_heading"],
                        "content": c["content"],
                        "content_hash": c["content_hash"],
                        "start_char": int(c["start_char"]),
                        "end_char": int(c["end_char"]),
                        "word_count": int(c["word_count"]),
                        "embedding_model": c["embedding_model"],
                        "metadata": _decode_json(c["metadata"], {}),
                        "created_at": c["created_at"],
                    }
                    for c in chunk_rows
                ]
        return doc

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            chunk_ids = [
                r["id"]
                for r in self._conn.execute(
                    "SELECT id FROM document_chunks WHERE document_id = ?", (document_id,)
                ).fetchall()
            ]
            for cid in chunk_ids:
                self._conn.execute("DELETE FROM document_chunks_fts WHERE chunk_id = ?", (cid,))
            cur = self._conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Retrieval & query history
    # ------------------------------------------------------------------
    def search_chunks(
        self,
        *,
        query_text: str,
        query_embedding: list[float],
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        source_name: str | None = None,
        file_extension: str | None = None,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        clauses = ["d.status = 'indexed'", "s.is_active = 1"]
        params: list[Any] = []
        if source_name:
            clauses.append("s.name = ?")
            params.append(source_name)
        if file_extension:
            clauses.append("d.file_extension = ?")
            params.append(file_extension.lower())
        where_sql = " AND ".join(clauses)

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    c.id AS chunk_id, c.document_id, d.title AS document_title,
                    d.file_name, d.raw_uri, s.name AS source_name, s.source_type,
                    c.chunk_index, c.section_heading, c.start_char, c.end_char,
                    c.content, c.embedding_blob, d.metadata AS document_metadata
                FROM document_chunks c
                JOIN documents d ON d.id = c.document_id
                JOIN sources s   ON s.id = c.source_id
                WHERE {where_sql}
                """,
                params,
            ).fetchall()

            if not rows:
                return []

            rows_by_id = {r["chunk_id"]: r for r in rows}

            # 1) Vector cosine ranking
            vec_scores: dict[str, float] = {}
            vec_ranks: dict[str, int] = {}
            if mode in {"vector", "hybrid"}:
                q_vec = np.asarray(query_embedding, dtype=np.float32)
                q_norm = float(np.linalg.norm(q_vec))
                if q_norm > 0.0:
                    q_vec = q_vec / q_norm
                scored_vec: list[tuple[str, float]] = []
                for r in rows:
                    c_vec = _blob_to_vec(r["embedding_blob"])
                    if c_vec.shape != q_vec.shape:
                        continue
                    c_norm = float(np.linalg.norm(c_vec))
                    sim = float(np.dot(q_vec, c_vec) / c_norm) if c_norm > 0.0 else 0.0
                    scored_vec.append((r["chunk_id"], max(0.0, sim)))
                scored_vec.sort(key=lambda item: item[1], reverse=True)
                for rank, (cid, score) in enumerate(scored_vec[: max(top_k * 5, 25)], start=1):
                    vec_scores[cid] = score
                    vec_ranks[cid] = rank

            # 2) Full-text FTS5 BM25 keyword ranking
            kw_scores: dict[str, float] = {}
            kw_ranks: dict[str, int] = {}
            if mode in {"keyword", "hybrid"}:
                fts_query = _safe_fts_query(query_text)
                if fts_query:
                    fts_rows = self._conn.execute(
                        """
                        SELECT chunk_id, bm25(document_chunks_fts, 2.0, 1.0) AS rank_score
                        FROM document_chunks_fts
                        WHERE document_chunks_fts MATCH ?
                        ORDER BY rank_score ASC
                        LIMIT ?
                        """,
                        (fts_query, max(top_k * 5, 25)),
                    ).fetchall()
                    rank = 0
                    for fr in fts_rows:
                        cid = fr["chunk_id"]
                        if cid not in rows_by_id:
                            continue
                        rank += 1
                        # SQLite bm25() is lower-is-better (negative); negate to positive relevance score.
                        kw_scores[cid] = max(0.0, -float(fr["rank_score"]))
                        kw_ranks[cid] = rank

        # 3) Combine via requested mode
        fused: list[tuple[str, float, float, float]] = []
        if mode == "vector":
            for cid, score in vec_scores.items():
                fused.append((cid, score, 0.0, score))
        elif mode == "keyword":
            for cid, score in kw_scores.items():
                fused.append((cid, 0.0, score, score))
        else:
            candidate_ids = set(vec_ranks.keys()) | set(kw_ranks.keys())
            for cid in candidate_ids:
                v_score = vec_scores.get(cid, 0.0)
                k_score = kw_scores.get(cid, 0.0)
                rrf = 0.0
                if cid in vec_ranks:
                    rrf += 1.0 / (rrf_k + vec_ranks[cid])
                if cid in kw_ranks:
                    rrf += 1.0 / (rrf_k + kw_ranks[cid])
                fused.append((cid, v_score, k_score, rrf))

        fused.sort(key=lambda item: (item[3], item[1], item[2]), reverse=True)
        results: list[RetrievedChunk] = []
        for cid, v_score, k_score, rrf_score in fused[:top_k]:
            r = rows_by_id[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    document_id=r["document_id"],
                    document_title=r["document_title"],
                    file_name=r["file_name"],
                    raw_uri=r["raw_uri"],
                    source_name=r["source_name"],
                    source_type=r["source_type"],
                    chunk_index=int(r["chunk_index"]),
                    section_heading=r["section_heading"],
                    start_char=int(r["start_char"]),
                    end_char=int(r["end_char"]),
                    content=r["content"],
                    document_metadata=_decode_json(r["document_metadata"], {}),
                    vector_score=round(v_score, 6),
                    keyword_score=round(k_score, 6),
                    rrf_score=round(rrf_score, 6),
                )
            )
        return results

    def log_query(
        self,
        *,
        query_text: str,
        query_embedding: list[float] | None,
        retrieval_mode: str,
        filters: dict[str, Any],
        top_k: int,
        result_count: int,
        top_score: float | None,
        latency_ms: float,
        retrieved_chunk_ids: list[str],
        user_id: str | None = None,
    ) -> dict[str, Any]:
        del query_embedding  # Stored in PostgreSQL; omitted from lightweight local SQLite log.
        qid = str(uuid.uuid4())
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO query_history (
                    id, query_text, retrieval_mode, filters, top_k, result_count,
                    top_score, latency_ms, retrieved_chunk_ids, user_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    qid,
                    query_text,
                    retrieval_mode,
                    json.dumps(filters),
                    top_k,
                    result_count,
                    top_score,
                    round(latency_ms, 3),
                    json.dumps(retrieved_chunk_ids),
                    user_id,
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM query_history WHERE id = ?", (qid,)).fetchone()
        return _query_row(row)

    def list_query_history(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[int, list[dict[str, Any]]]:
        with self._lock:
            total = int(self._conn.execute("SELECT COUNT(*) AS cnt FROM query_history").fetchone()["cnt"])
            rows = self._conn.execute(
                """
                SELECT * FROM query_history
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return total, [_query_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Counts & analytics
    # ------------------------------------------------------------------
    def get_counts(self) -> dict[str, int]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM sources) AS sources,
                    (SELECT COUNT(*) FROM documents WHERE status = 'indexed') AS documents,
                    (SELECT COUNT(*) FROM document_chunks) AS chunks,
                    (SELECT COUNT(*) FROM ingestion_runs) AS runs,
                    (SELECT COUNT(*) FROM query_history) AS queries
                """
            ).fetchone()
        return {k: int(row[k]) for k in row.keys()}

    def get_analytics_overview(self) -> dict[str, Any]:
        counts = self.get_counts()
        with self._lock:
            source_rows = self._conn.execute(
                """
                SELECT
                    s.id AS source_id,
                    s.name AS source_name,
                    s.source_type,
                    s.owner,
                    s.is_active,
                    COUNT(DISTINCT d.id) AS total_documents,
                    COALESCE(SUM(d.chunk_count), 0) AS total_chunks,
                    COALESCE(SUM(d.word_count), 0) AS total_words,
                    MAX(d.ingested_at) AS last_document_ingested_at,
                    (SELECT COUNT(*) FROM ingestion_runs r WHERE r.source_id = s.id) AS total_runs,
                    (SELECT COUNT(*) FROM ingestion_runs r WHERE r.source_id = s.id AND r.status = 'completed') AS completed_runs,
                    (SELECT COUNT(*) FROM ingestion_runs r WHERE r.source_id = s.id AND r.status = 'failed') AS failed_runs
                FROM sources s
                LEFT JOIN documents d ON d.source_id = s.id AND d.status = 'indexed'
                GROUP BY s.id
                ORDER BY total_documents DESC
                """
            ).fetchall()
            sources = [
                {
                    "source_id": r["source_id"],
                    "source_name": r["source_name"],
                    "source_type": r["source_type"],
                    "owner": r["owner"],
                    "is_active": bool(r["is_active"]),
                    "total_documents": int(r["total_documents"]),
                    "total_chunks": int(r["total_chunks"]),
                    "total_words": int(r["total_words"]),
                    "last_document_ingested_at": r["last_document_ingested_at"],
                    "total_runs": int(r["total_runs"]),
                    "completed_runs": int(r["completed_runs"]),
                    "failed_runs": int(r["failed_runs"]),
                }
                for r in source_rows
            ]

            qh_rows = self._conn.execute(
                "SELECT retrieval_mode, latency_ms, result_count, retrieved_chunk_ids FROM query_history"
            ).fetchall()

            by_mode: dict[str, list[tuple[float, int]]] = {}
            citation_counts: dict[str, int] = {}
            for q in qh_rows:
                by_mode.setdefault(q["retrieval_mode"], []).append(
                    (float(q["latency_ms"]), int(q["result_count"]))
                )
                for cid in _decode_json(q["retrieved_chunk_ids"], []):
                    citation_counts[cid] = citation_counts.get(cid, 0) + 1

            latency_by_mode: list[dict[str, Any]] = []
            for mode_name, pairs in sorted(by_mode.items(), key=lambda kv: len(kv[1]), reverse=True):
                lats = np.asarray([p[0] for p in pairs], dtype=np.float64)
                res_counts = np.asarray([p[1] for p in pairs], dtype=np.float64)
                latency_by_mode.append(
                    {
                        "retrieval_mode": mode_name,
                        "query_count": len(pairs),
                        "avg_latency_ms": round(float(np.mean(lats)), 2),
                        "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
                        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
                        "p99_latency_ms": round(float(np.percentile(lats, 99)), 2),
                        "avg_results": round(float(np.mean(res_counts)), 2),
                    }
                )

            top_cited: list[dict[str, Any]] = []
            if citation_counts:
                placeholders = ",".join("?" for _ in citation_counts)
                chunk_meta_rows = self._conn.execute(
                    f"""
                    SELECT c.id AS chunk_id, d.id AS document_id, d.title, s.name AS source_name
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    JOIN sources s   ON s.id = d.source_id
                    WHERE c.id IN ({placeholders})
                    """,
                    list(citation_counts.keys()),
                ).fetchall()
                doc_agg: dict[str, dict[str, Any]] = {}
                for r in chunk_meta_rows:
                    doc_id = r["document_id"]
                    entry = doc_agg.setdefault(
                        doc_id,
                        {
                            "document_id": doc_id,
                            "title": r["title"],
                            "source_name": r["source_name"],
                            "citation_count": 0,
                        },
                    )
                    entry["citation_count"] += citation_counts.get(r["chunk_id"], 0)
                top_cited = sorted(
                    doc_agg.values(), key=lambda d: d["citation_count"], reverse=True
                )[:10]

        return {
            "backend": self.backend_name,
            "totals": counts,
            "sources": sources,
            "latency_by_mode": latency_by_mode,
            "top_cited_documents": top_cited,
        }

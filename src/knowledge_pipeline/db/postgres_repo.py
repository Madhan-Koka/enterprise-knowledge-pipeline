"""Production PostgreSQL + pgvector repository implementation (psycopg v3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from knowledge_pipeline.db.base import ConflictError, KnowledgeRepository
from knowledge_pipeline.models import (
    CleanedDocument,
    ExtractedDocument,
    RetrievalMode,
    RetrievedChunk,
    TextChunk,
)


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{float(v):.8f}" for v in vec) + "]"


def _row_to_dict(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in row.items():
        if hasattr(value, "isoformat"):
            out[key] = value.isoformat()
        elif hasattr(value, "hex") and not isinstance(value, (str, bytes)):
            out[key] = str(value)
        elif isinstance(value, list):
            out[key] = [str(v) if hasattr(v, "hex") else v for v in value]
        else:
            out[key] = value
    return out


class PostgresVectorRepository(KnowledgeRepository):
    """PostgreSQL 16 + pgvector repository with HNSW + GIN hybrid search."""

    def __init__(self, database_url: str, *, schema_path: Path | None = None) -> None:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise ImportError(
                "psycopg is required for PostgreSQL URLs. "
                "Install with: pip install -r requirements-postgres.txt"
            ) from exc

        self._psycopg = psycopg
        self._dict_row = dict_row
        self._database_url = database_url
        self._schema_path = schema_path or (
            Path(__file__).resolve().parents[3] / "sql" / "001_init_schema.sql"
        )

    @property
    def backend_name(self) -> str:
        return "postgresql+pgvector"

    def _connect(self):
        return self._psycopg.connect(self._database_url, row_factory=self._dict_row)

    def init_schema(self) -> None:
        ddl = self._schema_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()

    def close(self) -> None:
        # Connections are short-lived and closed via context managers.
        return None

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
        sql = """
            INSERT INTO sources (name, source_type, uri_or_path, owner, description, metadata)
            VALUES (%s, %s, %s, %s, %s, %s::jsonb)
            RETURNING *
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        sql,
                        (name, source_type, uri_or_path, owner, description, json.dumps(metadata or {})),
                    )
                    row = cur.fetchone()
                conn.commit()
            return _row_to_dict(row)
        except self._psycopg.errors.UniqueViolation as exc:
            raise ConflictError(f"Source '{name}' already exists.") from exc

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM sources WHERE id = %s", (source_id,))
                row = cur.fetchone()
        return _row_to_dict(row) if row else None

    def get_source_by_name(self, name: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM sources WHERE name = %s", (name,))
                row = cur.fetchone()
        return _row_to_dict(row) if row else None

    def get_or_create_source(
        self,
        *,
        name: str,
        source_type: str = "local_fs",
        uri_or_path: str | None = None,
        owner: str = "data-engineering",
        description: str = "",
    ) -> dict[str, Any]:
        sql = """
            INSERT INTO sources (name, source_type, uri_or_path, owner, description)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name
            RETURNING *
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (name, source_type, uri_or_path, owner, description))
                row = cur.fetchone()
            conn.commit()
        return _row_to_dict(row)

    def list_sources(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM sources ORDER BY created_at DESC")
                rows = cur.fetchall()
        return [_row_to_dict(r) for r in rows]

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
        sql = """
            INSERT INTO ingestion_runs (source_id, trigger_type, status, metadata)
            VALUES (%s, %s, 'running', %s::jsonb)
            RETURNING *
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (source_id, trigger_type, json.dumps(metadata or {})))
                row = cur.fetchone()
            conn.commit()
        return _row_to_dict(row)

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
        sql = """
            UPDATE ingestion_runs
            SET status = %s,
                finished_at = NOW(),
                docs_discovered = %s,
                docs_processed = %s,
                docs_skipped = %s,
                docs_failed = %s,
                chunks_created = %s,
                error_summary = %s,
                metadata = COALESCE(metadata, '{}'::jsonb) || %s::jsonb
            WHERE id = %s
            RETURNING *
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        status,
                        docs_discovered,
                        docs_processed,
                        docs_skipped,
                        docs_failed,
                        chunks_created,
                        error_summary,
                        json.dumps(metadata or {}),
                        run_id,
                    ),
                )
                row = cur.fetchone()
            conn.commit()
        return _row_to_dict(row)

    def get_ingestion_run(self, run_id: str) -> dict[str, Any] | None:
        sql = """
            SELECT r.*, s.name AS source_name
            FROM ingestion_runs r
            JOIN sources s ON s.id = r.source_id
            WHERE r.id = %s
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (run_id,))
                row = cur.fetchone()
        return _row_to_dict(row) if row else None

    def list_ingestion_runs(self, *, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        sql = """
            SELECT r.*, s.name AS source_name
            FROM ingestion_runs r
            JOIN sources s ON s.id = r.source_id
            ORDER BY r.started_at DESC
            LIMIT %s OFFSET %s
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (limit, offset))
                rows = cur.fetchall()
        return [_row_to_dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Documents & chunks
    # ------------------------------------------------------------------
    def document_exists_by_hash(self, source_id: str, content_hash: str) -> dict[str, Any] | None:
        sql = "SELECT * FROM documents WHERE source_id = %s AND content_hash = %s"
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (source_id, content_hash))
                row = cur.fetchone()
        return _row_to_dict(row) if row else None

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

        doc_metadata = dict(extracted.metadata)
        if cleaned.redaction_counts:
            doc_metadata["redaction_counts"] = cleaned.redaction_counts

        doc_sql = """
            INSERT INTO documents (
                source_id, ingestion_run_id, external_key, title, file_name,
                file_extension, mime_type, raw_uri, content_hash, byte_size,
                char_count, word_count, chunk_count, language, version, status,
                pii_redacted, metadata
            )
            VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, 1, 'indexed',
                %s, %s::jsonb
            )
            RETURNING *
        """
        chunk_sql = """
            INSERT INTO document_chunks (
                document_id, source_id, chunk_index, section_heading, content,
                content_hash, start_char, end_char, word_count, embedding_model,
                embedding, metadata
            )
            VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s::vector, %s::jsonb
            )
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        doc_sql,
                        (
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
                            cleaned.pii_redacted,
                            json.dumps(doc_metadata),
                        ),
                    )
                    doc_row = cur.fetchone()
                    doc_id = doc_row["id"]

                    for chunk, vec in zip(chunks, embeddings, strict=True):
                        cur.execute(
                            chunk_sql,
                            (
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
                                _vector_literal(vec),
                                json.dumps(chunk.metadata),
                            ),
                        )
                conn.commit()
            return _row_to_dict(doc_row)
        except self._psycopg.errors.UniqueViolation as exc:
            raise ConflictError("Duplicate document content hash for this source.") from exc

    def list_documents(
        self,
        *,
        source_name: str | None = None,
        status: str | None = None,
        file_extension: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        where_clauses: list[str] = ["TRUE"]
        params: list[Any] = []
        if source_name:
            where_clauses.append("s.name = %s")
            params.append(source_name)
        if status:
            where_clauses.append("d.status = %s")
            params.append(status)
        if file_extension:
            where_clauses.append("d.file_extension = %s")
            params.append(file_extension.lower())
        where_sql = " AND ".join(where_clauses)

        count_sql = f"""
            SELECT COUNT(*) AS total
            FROM documents d
            JOIN sources s ON s.id = d.source_id
            WHERE {where_sql}
        """
        data_sql = f"""
            SELECT d.*, s.name AS source_name
            FROM documents d
            JOIN sources s ON s.id = d.source_id
            WHERE {where_sql}
            ORDER BY d.ingested_at DESC
            LIMIT %s OFFSET %s
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(count_sql, params)
                total = int(cur.fetchone()["total"])
                cur.execute(data_sql, [*params, limit, offset])
                rows = cur.fetchall()
        return total, [_row_to_dict(r) for r in rows]

    def get_document(self, document_id: str, *, include_chunks: bool = False) -> dict[str, Any] | None:
        doc_sql = """
            SELECT d.*, s.name AS source_name
            FROM documents d
            JOIN sources s ON s.id = d.source_id
            WHERE d.id = %s
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(doc_sql, (document_id,))
                row = cur.fetchone()
                if not row:
                    return None
                doc = _row_to_dict(row)
                if include_chunks:
                    cur.execute(
                        """
                        SELECT id, chunk_index, section_heading, content, content_hash,
                               start_char, end_char, word_count, embedding_model, metadata, created_at
                        FROM document_chunks
                        WHERE document_id = %s
                        ORDER BY chunk_index ASC
                        """,
                        (document_id,),
                    )
                    doc["chunks"] = [_row_to_dict(c) for c in cur.fetchall()]
        return doc

    def delete_document(self, document_id: str) -> bool:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE id = %s", (document_id,))
                deleted = cur.rowcount > 0
            conn.commit()
        return deleted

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
        vec_lit = _vector_literal(query_embedding)
        ext = file_extension.lower() if file_extension else None
        candidate_limit = max(top_k * 5, 25)

        if mode == "vector":
            sql = """
                SELECT
                    c.id AS chunk_id, c.document_id, d.title AS document_title,
                    d.file_name, d.raw_uri, s.name AS source_name, s.source_type,
                    c.chunk_index, c.section_heading, c.start_char, c.end_char,
                    c.content, d.metadata AS document_metadata,
                    GREATEST(0.0, 1.0 - (c.embedding <=> %s::vector)) AS vector_score,
                    0.0 AS keyword_score,
                    GREATEST(0.0, 1.0 - (c.embedding <=> %s::vector)) AS rrf_score
                FROM document_chunks c
                JOIN documents d ON d.id = c.document_id
                JOIN sources s   ON s.id = c.source_id
                WHERE d.status = 'indexed'
                  AND s.is_active = TRUE
                  AND (%s::text IS NULL OR s.name = %s)
                  AND (%s::text IS NULL OR d.file_extension = %s)
                ORDER BY c.embedding <=> %s::vector ASC
                LIMIT %s
            """
            params = (vec_lit, vec_lit, source_name, source_name, ext, ext, vec_lit, top_k)
        elif mode == "keyword":
            sql = """
                SELECT
                    c.id AS chunk_id, c.document_id, d.title AS document_title,
                    d.file_name, d.raw_uri, s.name AS source_name, s.source_type,
                    c.chunk_index, c.section_heading, c.start_char, c.end_char,
                    c.content, d.metadata AS document_metadata,
                    0.0 AS vector_score,
                    ts_rank_cd(c.search_tsv, websearch_to_tsquery('english', %s)) AS keyword_score,
                    ts_rank_cd(c.search_tsv, websearch_to_tsquery('english', %s)) AS rrf_score
                FROM document_chunks c
                JOIN documents d ON d.id = c.document_id
                JOIN sources s   ON s.id = c.source_id
                WHERE d.status = 'indexed'
                  AND s.is_active = TRUE
                  AND (%s::text IS NULL OR s.name = %s)
                  AND (%s::text IS NULL OR d.file_extension = %s)
                  AND c.search_tsv @@ websearch_to_tsquery('english', %s)
                ORDER BY keyword_score DESC
                LIMIT %s
            """
            params = (query_text, query_text, source_name, source_name, ext, ext, query_text, top_k)
        else:
            sql = """
                WITH vector_candidates AS (
                    SELECT
                        c.id AS chunk_id,
                        GREATEST(0.0, 1.0 - (c.embedding <=> %s::vector)) AS vector_score,
                        ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector ASC) AS vec_rank
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    JOIN sources s   ON s.id = c.source_id
                    WHERE d.status = 'indexed'
                      AND s.is_active = TRUE
                      AND (%s::text IS NULL OR s.name = %s)
                      AND (%s::text IS NULL OR d.file_extension = %s)
                    ORDER BY c.embedding <=> %s::vector ASC
                    LIMIT %s
                ),
                keyword_candidates AS (
                    SELECT
                        c.id AS chunk_id,
                        ts_rank_cd(c.search_tsv, websearch_to_tsquery('english', %s)) AS keyword_score,
                        ROW_NUMBER() OVER (
                            ORDER BY ts_rank_cd(c.search_tsv, websearch_to_tsquery('english', %s)) DESC
                        ) AS kw_rank
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    JOIN sources s   ON s.id = c.source_id
                    WHERE d.status = 'indexed'
                      AND s.is_active = TRUE
                      AND (%s::text IS NULL OR s.name = %s)
                      AND (%s::text IS NULL OR d.file_extension = %s)
                      AND c.search_tsv @@ websearch_to_tsquery('english', %s)
                    ORDER BY keyword_score DESC
                    LIMIT %s
                ),
                fused AS (
                    SELECT
                        COALESCE(v.chunk_id, k.chunk_id) AS chunk_id,
                        COALESCE(v.vector_score, 0.0) AS vector_score,
                        COALESCE(k.keyword_score, 0.0) AS keyword_score,
                        COALESCE(1.0 / (%s + v.vec_rank), 0.0)
                            + COALESCE(1.0 / (%s + k.kw_rank), 0.0) AS rrf_score
                    FROM vector_candidates v
                    FULL OUTER JOIN keyword_candidates k ON v.chunk_id = k.chunk_id
                )
                SELECT
                    c.id AS chunk_id, c.document_id, d.title AS document_title,
                    d.file_name, d.raw_uri, s.name AS source_name, s.source_type,
                    c.chunk_index, c.section_heading, c.start_char, c.end_char,
                    c.content, d.metadata AS document_metadata,
                    f.vector_score, f.keyword_score, f.rrf_score
                FROM fused f
                JOIN document_chunks c ON c.id = f.chunk_id
                JOIN documents d       ON d.id = c.document_id
                JOIN sources s         ON s.id = c.source_id
                ORDER BY f.rrf_score DESC, f.vector_score DESC
                LIMIT %s
            """
            params = (
                vec_lit,
                vec_lit,
                source_name,
                source_name,
                ext,
                ext,
                vec_lit,
                candidate_limit,
                query_text,
                query_text,
                source_name,
                source_name,
                ext,
                ext,
                query_text,
                candidate_limit,
                rrf_k,
                rrf_k,
                top_k,
            )

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()

        return [
            RetrievedChunk(
                chunk_id=str(r["chunk_id"]),
                document_id=str(r["document_id"]),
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
                document_metadata=r["document_metadata"] or {},
                vector_score=round(float(r["vector_score"]), 6),
                keyword_score=round(float(r["keyword_score"]), 6),
                rrf_score=round(float(r["rrf_score"]), 6),
            )
            for r in rows
        ]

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
        sql = """
            INSERT INTO query_history (
                query_text, query_embedding, retrieval_mode, filters,
                top_k, result_count, top_score, latency_ms, retrieved_chunk_ids, user_id
            )
            VALUES (%s, %s::vector, %s, %s::jsonb, %s, %s, %s, %s, %s::uuid[], %s)
            RETURNING id, query_text, retrieval_mode, filters, top_k, result_count,
                      top_score, latency_ms, retrieved_chunk_ids, user_id, created_at
        """
        vec_lit = _vector_literal(query_embedding) if query_embedding is not None else None
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        query_text,
                        vec_lit,
                        retrieval_mode,
                        json.dumps(filters),
                        top_k,
                        result_count,
                        top_score,
                        round(latency_ms, 3),
                        retrieved_chunk_ids,
                        user_id,
                    ),
                )
                row = cur.fetchone()
            conn.commit()
        return _row_to_dict(row)

    def list_query_history(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[int, list[dict[str, Any]]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS total FROM query_history")
                total = int(cur.fetchone()["total"])
                cur.execute(
                    """
                    SELECT id, query_text, retrieval_mode, filters, top_k, result_count,
                           top_score, latency_ms, retrieved_chunk_ids, user_id, created_at
                    FROM query_history
                    ORDER BY created_at DESC
                    LIMIT %s OFFSET %s
                    """,
                    (limit, offset),
                )
                rows = cur.fetchall()
        return total, [_row_to_dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Counts & analytics
    # ------------------------------------------------------------------
    def get_counts(self) -> dict[str, int]:
        sql = """
            SELECT
                (SELECT COUNT(*) FROM sources) AS sources,
                (SELECT COUNT(*) FROM documents WHERE status = 'indexed') AS documents,
                (SELECT COUNT(*) FROM document_chunks) AS chunks,
                (SELECT COUNT(*) FROM ingestion_runs) AS runs,
                (SELECT COUNT(*) FROM query_history) AS queries
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                row = cur.fetchone()
        return {k: int(v) for k, v in row.items()}

    def get_analytics_overview(self) -> dict[str, Any]:
        counts = self.get_counts()
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM v_source_ingestion_summary ORDER BY total_documents DESC")
                sources = [_row_to_dict(r) for r in cur.fetchall()]

                cur.execute(
                    """
                    SELECT
                        retrieval_mode,
                        COUNT(*) AS query_count,
                        ROUND(AVG(latency_ms)::numeric, 2) AS avg_latency_ms,
                        ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p50_latency_ms,
                        ROUND(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p95_latency_ms,
                        ROUND(PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p99_latency_ms,
                        ROUND(AVG(result_count)::numeric, 2) AS avg_results
                    FROM query_history
                    GROUP BY retrieval_mode
                    ORDER BY query_count DESC
                    """
                )
                latency_by_mode = [
                    {k: float(v) if k.endswith("_ms") or k == "avg_results" else v for k, v in r.items()}
                    for r in cur.fetchall()
                ]

                cur.execute(
                    """
                    SELECT
                        d.id AS document_id,
                        d.title,
                        s.name AS source_name,
                        COUNT(*) AS citation_count
                    FROM query_history qh
                    CROSS JOIN LATERAL unnest(qh.retrieved_chunk_ids) AS cited_chunk_id
                    JOIN document_chunks c ON c.id = cited_chunk_id
                    JOIN documents d       ON d.id = c.document_id
                    JOIN sources s         ON s.id = d.source_id
                    GROUP BY d.id, d.title, s.name
                    ORDER BY citation_count DESC
                    LIMIT 10
                    """
                )
                top_cited = [_row_to_dict(r) for r in cur.fetchall()]

        return {
            "backend": self.backend_name,
            "totals": counts,
            "sources": sources,
            "latency_by_mode": latency_by_mode,
            "top_cited_documents": top_cited,
        }

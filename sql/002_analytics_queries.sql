-- ============================================================================
-- Enterprise Data Ingestion & Knowledge Pipeline
-- Analytical & Retrieval SQL Queries (PostgreSQL + pgvector)
-- ============================================================================

-- 1. Hybrid Search with Reciprocal Rank Fusion (RRF)
--    Combines pgvector HNSW cosine similarity with GIN full-text ranking.
-- Parameters:
--   $1: query_embedding (vector(384))
--   $2: query_text      (text)
--   $3: source_name     (text, nullable)
--   $4: file_extension  (text, nullable)
--   $5: top_k           (integer)
--   $6: candidate_limit (integer, e.g. GREATEST(top_k * 5, 25))
--   $7: rrf_k           (integer, default 60)
WITH vector_candidates AS (
    SELECT
        c.id                                        AS chunk_id,
        1 - (c.embedding <=> $1::vector)            AS vector_score,
        ROW_NUMBER() OVER (ORDER BY c.embedding <=> $1::vector ASC) AS vec_rank
    FROM document_chunks c
    JOIN documents d ON d.id = c.document_id
    JOIN sources s   ON s.id = c.source_id
    WHERE d.status = 'indexed'
      AND s.is_active = TRUE
      AND ($3::text IS NULL OR s.name = $3)
      AND ($4::text IS NULL OR d.file_extension = $4)
    ORDER BY c.embedding <=> $1::vector ASC
    LIMIT $6
),
keyword_candidates AS (
    SELECT
        c.id                                        AS chunk_id,
        ts_rank_cd(c.search_tsv, websearch_to_tsquery('english', $2)) AS keyword_score,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(c.search_tsv, websearch_to_tsquery('english', $2)) DESC
        ) AS kw_rank
    FROM document_chunks c
    JOIN documents d ON d.id = c.document_id
    JOIN sources s   ON s.id = c.source_id
    WHERE d.status = 'indexed'
      AND s.is_active = TRUE
      AND ($3::text IS NULL OR s.name = $3)
      AND ($4::text IS NULL OR d.file_extension = $4)
      AND c.search_tsv @@ websearch_to_tsquery('english', $2)
    ORDER BY keyword_score DESC
    LIMIT $6
),
fused AS (
    SELECT
        COALESCE(v.chunk_id, k.chunk_id)            AS chunk_id,
        COALESCE(v.vector_score, 0.0)               AS vector_score,
        COALESCE(k.keyword_score, 0.0)              AS keyword_score,
        COALESCE(1.0 / ($7 + v.vec_rank), 0.0)
            + COALESCE(1.0 / ($7 + k.kw_rank), 0.0) AS rrf_score
    FROM vector_candidates v
    FULL OUTER JOIN keyword_candidates k ON v.chunk_id = k.chunk_id
)
SELECT
    c.id                AS chunk_id,
    c.document_id,
    d.title             AS document_title,
    d.file_name,
    d.raw_uri,
    s.name              AS source_name,
    s.source_type,
    c.chunk_index,
    c.section_heading,
    c.start_char,
    c.end_char,
    c.content,
    d.metadata          AS document_metadata,
    f.vector_score,
    f.keyword_score,
    f.rrf_score
FROM fused f
JOIN document_chunks c ON c.id = f.chunk_id
JOIN documents d       ON d.id = c.document_id
JOIN sources s         ON s.id = c.source_id
ORDER BY f.rrf_score DESC, f.vector_score DESC
LIMIT $5;

-- 2. Ingestion Pipeline Health & Deduplication Efficiency (last 30 days)
SELECT
    s.name AS source_name,
    COUNT(r.id) AS run_count,
    SUM(r.docs_discovered) AS docs_discovered,
    SUM(r.docs_processed)  AS docs_processed,
    SUM(r.docs_skipped)    AS docs_deduplicated,
    SUM(r.docs_failed)     AS docs_failed,
    ROUND(
        100.0 * SUM(r.docs_skipped) / NULLIF(SUM(r.docs_discovered), 0),
        2
    ) AS dedup_rate_pct,
    ROUND(
        AVG(EXTRACT(EPOCH FROM (r.finished_at - r.started_at)) * 1000)::numeric,
        2
    ) AS avg_run_duration_ms
FROM sources s
LEFT JOIN ingestion_runs r
    ON r.source_id = s.id
   AND r.started_at >= NOW() - INTERVAL '30 days'
GROUP BY s.name
ORDER BY docs_processed DESC NULLS LAST;

-- 3. Query Latency Percentiles (p50, p95, p99) by Retrieval Mode
SELECT
    retrieval_mode,
    COUNT(*)                                                                AS query_count,
    ROUND(AVG(latency_ms)::numeric, 2)                                      AS avg_latency_ms,
    ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p50_latency_ms,
    ROUND(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p95_latency_ms,
    ROUND(PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p99_latency_ms,
    ROUND(AVG(result_count)::numeric, 2)                                    AS avg_results
FROM query_history
GROUP BY retrieval_mode
ORDER BY query_count DESC;

-- 4. Most Frequently Cited Documents
SELECT
    d.id            AS document_id,
    d.title,
    s.name          AS source_name,
    COUNT(*)        AS citation_count,
    MAX(qh.created_at) AS last_cited_at
FROM query_history qh
CROSS JOIN LATERAL unnest(qh.retrieved_chunk_ids) AS cited_chunk_id
JOIN document_chunks c ON c.id = cited_chunk_id
JOIN documents d       ON d.id = c.document_id
JOIN sources s         ON s.id = d.source_id
GROUP BY d.id, d.title, s.name
ORDER BY citation_count DESC
LIMIT 15;

-- 5. Data Quality Audit: Indexed documents missing chunks or stale (> 90 days)
SELECT
    d.id,
    s.name AS source_name,
    d.title,
    d.status,
    d.chunk_count,
    COUNT(c.id) AS actual_chunk_rows,
    d.ingested_at,
    CASE
        WHEN COUNT(c.id) = 0 THEN 'missing_chunks'
        WHEN d.chunk_count <> COUNT(c.id) THEN 'chunk_count_mismatch'
        WHEN d.ingested_at < NOW() - INTERVAL '90 days' THEN 'stale_document'
        ELSE 'healthy'
    END AS quality_flag
FROM documents d
JOIN sources s ON s.id = d.source_id
LEFT JOIN document_chunks c ON c.document_id = d.id
GROUP BY d.id, s.name, d.title, d.status, d.chunk_count, d.ingested_at
HAVING COUNT(c.id) = 0
    OR d.chunk_count <> COUNT(c.id)
    OR d.ingested_at < NOW() - INTERVAL '90 days'
ORDER BY d.ingested_at ASC;

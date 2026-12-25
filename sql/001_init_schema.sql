-- ============================================================================
-- Enterprise Data Ingestion & Knowledge Pipeline
-- Schema DDL for PostgreSQL 16 + pgvector
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- Keep updated_at timestamps consistent on every row update.
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ----------------------------------------------------------------------------
-- 1. sources: Registry of upstream document sources for provenance tracking
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sources (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name            VARCHAR(120) NOT NULL UNIQUE,
    source_type     VARCHAR(40)  NOT NULL
        CHECK (source_type IN ('local_fs', 'api_upload', 's3', 'sharepoint', 'confluence', 'web', 'database')),
    uri_or_path     TEXT,
    owner           VARCHAR(120) NOT NULL DEFAULT 'data-engineering',
    description     TEXT         NOT NULL DEFAULT '',
    is_active       BOOLEAN      NOT NULL DEFAULT TRUE,
    metadata        JSONB        NOT NULL DEFAULT '{}'::jsonb
        CHECK (jsonb_typeof(metadata) = 'object'),
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

DROP TRIGGER IF EXISTS trg_sources_updated_at ON sources;
CREATE TRIGGER trg_sources_updated_at
    BEFORE UPDATE ON sources
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- ----------------------------------------------------------------------------
-- 2. ingestion_runs: Audit log for every ETL batch or upload execution
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ingestion_runs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id       UUID         NOT NULL REFERENCES sources(id) ON DELETE RESTRICT,
    trigger_type    VARCHAR(30)  NOT NULL DEFAULT 'manual'
        CHECK (trigger_type IN ('manual', 'api_upload', 'scheduled', 'backfill')),
    status          VARCHAR(20)  NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'completed', 'partial', 'failed')),
    started_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    finished_at     TIMESTAMPTZ,
    docs_discovered INTEGER      NOT NULL DEFAULT 0 CHECK (docs_discovered >= 0),
    docs_processed  INTEGER      NOT NULL DEFAULT 0 CHECK (docs_processed >= 0),
    docs_skipped    INTEGER      NOT NULL DEFAULT 0 CHECK (docs_skipped >= 0),
    docs_failed     INTEGER      NOT NULL DEFAULT 0 CHECK (docs_failed >= 0),
    chunks_created  INTEGER      NOT NULL DEFAULT 0 CHECK (chunks_created >= 0),
    error_summary   TEXT,
    metadata        JSONB        NOT NULL DEFAULT '{}'::jsonb
        CHECK (jsonb_typeof(metadata) = 'object'),
    CONSTRAINT chk_ingestion_time_order
        CHECK (finished_at IS NULL OR finished_at >= started_at)
);

CREATE INDEX IF NOT EXISTS idx_ingestion_runs_source_started
    ON ingestion_runs (source_id, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_ingestion_runs_status
    ON ingestion_runs (status);

-- ----------------------------------------------------------------------------
-- 3. documents: Canonical metadata & lineage for ingested unstructured docs
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id         UUID         NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    ingestion_run_id  UUID         REFERENCES ingestion_runs(id) ON DELETE SET NULL,
    external_key      TEXT         NOT NULL,
    title             TEXT         NOT NULL CHECK (length(trim(title)) > 0),
    file_name         TEXT         NOT NULL,
    file_extension    VARCHAR(16)  NOT NULL DEFAULT '',
    mime_type         VARCHAR(120) NOT NULL DEFAULT 'application/octet-stream',
    raw_uri           TEXT,
    content_hash      CHAR(64)     NOT NULL
        CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    byte_size         BIGINT       NOT NULL CHECK (byte_size >= 0),
    char_count        INTEGER      NOT NULL CHECK (char_count >= 0),
    word_count        INTEGER      NOT NULL CHECK (word_count >= 0),
    chunk_count       INTEGER      NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
    language          VARCHAR(16)  NOT NULL DEFAULT 'en',
    version           INTEGER      NOT NULL DEFAULT 1 CHECK (version >= 1),
    status            VARCHAR(20)  NOT NULL DEFAULT 'indexed'
        CHECK (status IN ('pending', 'indexed', 'failed', 'archived')),
    pii_redacted      BOOLEAN      NOT NULL DEFAULT FALSE,
    metadata          JSONB        NOT NULL DEFAULT '{}'::jsonb
        CHECK (jsonb_typeof(metadata) = 'object'),
    ingested_at       TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_documents_source_content_hash UNIQUE (source_id, content_hash)
);

CREATE INDEX IF NOT EXISTS idx_documents_source_status
    ON documents (source_id, status);
CREATE INDEX IF NOT EXISTS idx_documents_external_key
    ON documents (source_id, external_key);
CREATE INDEX IF NOT EXISTS idx_documents_metadata_gin
    ON documents USING GIN (metadata);
CREATE INDEX IF NOT EXISTS idx_documents_ingested_at
    ON documents (ingested_at DESC);

DROP TRIGGER IF EXISTS trg_documents_updated_at ON documents;
CREATE TRIGGER trg_documents_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- ----------------------------------------------------------------------------
-- 4. document_chunks: Chunked text + pgvector embeddings + full-text tsvector
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS document_chunks (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id       UUID         NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    source_id         UUID         NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    chunk_index       INTEGER      NOT NULL CHECK (chunk_index >= 0),
    section_heading   TEXT,
    content           TEXT         NOT NULL CHECK (length(trim(content)) > 0),
    content_hash      CHAR(64)     NOT NULL CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    start_char        INTEGER      NOT NULL CHECK (start_char >= 0),
    end_char          INTEGER      NOT NULL,
    word_count        INTEGER      NOT NULL CHECK (word_count > 0),
    embedding_model   VARCHAR(100) NOT NULL DEFAULT 'local-hashed-v1',
    embedding         vector(384)  NOT NULL,
    search_tsv        TSVECTOR     GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(section_heading, '')), 'A') ||
        setweight(to_tsvector('english', content), 'B')
    ) STORED,
    metadata          JSONB        NOT NULL DEFAULT '{}'::jsonb
        CHECK (jsonb_typeof(metadata) = 'object'),
    created_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_chunk_char_bounds CHECK (end_char > start_char),
    CONSTRAINT uq_document_chunk_index UNIQUE (document_id, chunk_index)
);

-- Approximate Nearest Neighbor index (HNSW) for fast cosine similarity search.
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Inverted full-text index for lexical / BM25-style ranking.
CREATE INDEX IF NOT EXISTS idx_chunks_search_tsv_gin
    ON document_chunks
    USING GIN (search_tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_source_doc
    ON document_chunks (source_id, document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_metadata_gin
    ON document_chunks USING GIN (metadata);

-- ----------------------------------------------------------------------------
-- 5. query_history: Retrieval audit trail, latency telemetry, and evaluation
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS query_history (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_text          TEXT         NOT NULL CHECK (length(trim(query_text)) > 0),
    query_embedding     vector(384),
    retrieval_mode      VARCHAR(20)  NOT NULL DEFAULT 'hybrid'
        CHECK (retrieval_mode IN ('vector', 'keyword', 'hybrid')),
    filters             JSONB        NOT NULL DEFAULT '{}'::jsonb
        CHECK (jsonb_typeof(filters) = 'object'),
    top_k               INTEGER      NOT NULL CHECK (top_k BETWEEN 1 AND 50),
    result_count        INTEGER      NOT NULL CHECK (result_count >= 0),
    top_score           DOUBLE PRECISION CHECK (top_score IS NULL OR top_score >= 0),
    latency_ms          DOUBLE PRECISION NOT NULL CHECK (latency_ms >= 0),
    retrieved_chunk_ids UUID[]       NOT NULL DEFAULT '{}'::uuid[],
    user_id             VARCHAR(120),
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_query_history_created_at
    ON query_history (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_query_history_mode
    ON query_history (retrieval_mode);

-- ----------------------------------------------------------------------------
-- Helpful read-only view for source health reporting
-- ----------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_source_ingestion_summary AS
SELECT
    s.id                                AS source_id,
    s.name                              AS source_name,
    s.source_type,
    s.owner,
    s.is_active,
    COUNT(DISTINCT d.id)                AS total_documents,
    COALESCE(SUM(d.chunk_count), 0)     AS total_chunks,
    COALESCE(SUM(d.word_count), 0)      AS total_words,
    MAX(d.ingested_at)                  AS last_document_ingested_at,
    COUNT(DISTINCT r.id)                AS total_runs,
    COUNT(DISTINCT r.id) FILTER (WHERE r.status = 'completed') AS completed_runs,
    COUNT(DISTINCT r.id) FILTER (WHERE r.status = 'failed')    AS failed_runs
FROM sources s
LEFT JOIN documents d      ON d.source_id = s.id AND d.status = 'indexed'
LEFT JOIN ingestion_runs r ON r.source_id = s.id
GROUP BY s.id, s.name, s.source_type, s.owner, s.is_active;

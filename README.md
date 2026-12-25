# Enterprise Data Ingestion & Knowledge Pipeline

End-to-end Python ETL and knowledge ingestion pipeline that extracts, cleans, PII-redacts, chunks, embeds, and indexes unstructured enterprise documents into **PostgreSQL 16 + `pgvector`** (with a zero-dependency local SQLite + FTS5 + NumPy backend for instant offline execution and testing).

Exposes **FastAPI REST endpoints** and a **CLI** returning source-grounded excerpts with exact character-offset citations, hybrid Reciprocal Rank Fusion (RRF) search, and full SQL query telemetry.

## Architecture

```text
Unstructured Sources (.md, .txt, .pdf, .docx, .html, .json, .csv)
          │
          ▼
   [Extractors] ──► multi-format text + structured metadata extraction
          │
          ▼
    [Cleaners]  ──► Unicode NFKC, control-char strip, PII redaction, SHA-256 hash
          │
          ▼
  [Deduplicate] ──► UNIQUE (source_id, content_hash) idempotency check
          │
          ▼
    [Chunkers]  ──► section-aware sliding window w/ overlap & exact char offsets
          │
          ▼
   [Embedders]  ──► pluggable 384-dim vectors (LocalHashed | OpenAI | SentenceTransformers)
          │
          ▼
┌──────────────────────────────────────────────────────────┐
│ PostgreSQL 16 + pgvector  (or local SQLite+FTS5+NumPy)   │
│  • sources           • document_chunks (HNSW + GIN tsv)  │
│  • ingestion_runs    • query_history (latency & audit)   │
│  • documents         • v_source_ingestion_summary view   │
└──────────────────────────────────────────────────────────┘
          │
          ▼
   [FastAPI REST API / CLI] ──► Hybrid RRF search + cited source-grounded answers
```

## Project Structure

```text
enterprise-knowledge-pipeline/
├── sql/
│   ├── 001_init_schema.sql       # PostgreSQL 16 + pgvector DDL, constraints, triggers, HNSW & GIN indexes
│   └── 002_analytics_queries.sql # Hybrid RRF SQL query, health/dedup metrics, latency percentiles, audit checks
├── data/sample_docs/             # Sample enterprise corpus (md, txt, html, json, csv)
├── src/knowledge_pipeline/
│   ├── config.py                 # Env-driven Settings dataclass
│   ├── models.py                 # Domain dataclasses & Pydantic API schemas
│   ├── extractors.py             # .txt, .md, .html, .json, .csv, .pdf, .docx extractors
│   ├── cleaners.py               # Normalization, PII redaction, SHA-256 hashing
│   ├── chunkers.py               # Section-aware overlapping chunker with provenance offsets
│   ├── embeddings.py             # LocalHashedEmbedder, OpenAIEmbedder, SentenceTransformerEmbedder
│   ├── pipeline.py               # ETL orchestrator with run-level audit logging
│   ├── retrieval.py              # Source-grounded answer builder & citation formatter
│   ├── db/
│   │   ├── base.py               # Repository contract
│   │   ├── postgres_repo.py      # Production psycopg3 + pgvector HNSW/GIN RRF repository
│   │   ├── sqlite_repo.py        # Zero-dep SQLite + FTS5 + NumPy repository
│   │   └── factory.py            # Backend selector from DATABASE_URL
│   ├── api.py                    # FastAPI REST service
│   └── cli.py                    # CLI (`ekp`)
├── tests/                        # Unit + integration + REST API tests
├── Dockerfile
└── docker-compose.yml            # pgvector/pgvector:pg16 + FastAPI container
```

## Quick Start (Local — Zero External Dependencies)

```bash
pip install -r requirements.txt
set PYTHONPATH=src

# 1. Initialize local database schema
python -m knowledge_pipeline.cli init-db

# 2. Ingest sample enterprise docs
python -m knowledge_pipeline.cli ingest data/sample_docs --source enterprise-docs

# 3. Run a hybrid source-grounded query
python -m knowledge_pipeline.cli query "What is the SEV-1 escalation SLA?" --mode hybrid --top-k 3

# 4. View pipeline analytics
python -m knowledge_pipeline.cli stats

# 5. Start the Web UI + REST API
#    Web UI:     http://localhost:8000/
#    Swagger UI: http://localhost:8000/docs
uvicorn knowledge_pipeline.api:app --reload
```

## Production Run (Docker + PostgreSQL 16 + `pgvector`)

```bash
docker compose up --build
```

Docker Compose automatically initializes `sql/001_init_schema.sql` with:
- `vector` & `pgcrypto` extensions
- `sources`, `ingestion_runs`, `documents`, `document_chunks`, and `query_history` tables
- Strict `NOT NULL`, `FOREIGN KEY`, `CHECK`, `UNIQUE (source_id, content_hash)`, and `updated_at` triggers
- `HNSW` cosine index (`vector_cosine_ops`, `m = 16`, `ef_construction = 64`) on `document_chunks.embedding`
- `GIN` index on generated weighted `tsvector` column `document_chunks.search_tsv`
- `v_source_ingestion_summary` reporting view

## Key REST Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Readiness probe, backend info, index counts |
| `POST` | `/api/v1/sources` | Register a logical document source |
| `GET` | `/api/v1/sources` | List registered sources |
| `POST` | `/api/v1/ingest/upload` | Upload and run ETL on a single file (with dedup) |
| `POST` | `/api/v1/ingest/directory` | Batch-ingest a directory with run audit logging |
| `GET` | `/api/v1/ingest/runs` | List ETL ingestion run history |
| `GET` | `/api/v1/documents` | Filter/paginate indexed documents |
| `GET` | `/api/v1/documents/{id}` | Inspect document metadata and chunks |
| `DELETE` | `/api/v1/documents/{id}` | Delete document and cascade chunks/indexes |
| `POST` | `/api/v1/query` | Hybrid / vector / keyword search with cited answer |
| `GET` | `/api/v1/queries/history` | Paginated query audit trail & latency metrics |
| `GET` | `/api/v1/analytics/overview` | Source coverage, latency p50/p95/p99, top cited docs |

### Example Request

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How long are query_history records retained?", "mode": "hybrid", "top_k": 3}'
```

## Running Tests

Works with both stdlib `unittest` and `pytest`:

```bash
# Zero extra dependencies
set PYTHONPATH=src
python -m unittest discover -s tests -v

# Or with pytest
pip install -e ".[dev]"
pytest -v
```

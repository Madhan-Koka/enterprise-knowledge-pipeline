# Enterprise Data Ingestion & Knowledge Pipeline (DocSearch)

End-to-end Python ETL and knowledge ingestion pipeline that extracts, cleans, PII-redacts, chunks, embeds, and indexes unstructured enterprise documents into **PostgreSQL 16 + `pgvector`** (with a zero-dependency local **SQLite + FTS5 + NumPy** backend for instant offline execution and testing).

Includes:
- **DocSearch Web UI** (`http://localhost:8000/`) — clean search, file upload, and document reader
- **FastAPI REST API & Swagger UI** (`http://localhost:8000/docs`)
- **CLI (`ekp`)** for schema setup, batch ingestion, querying, and analytics
- **Hybrid RRF retrieval** returning source-grounded excerpts with citations and query audit logs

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
 [DocSearch UI / FastAPI / CLI] ──► Hybrid RRF search + cited source-grounded answers
```

## Prerequisites

- **Python 3.11+** (tested on Python 3.12) and `git`
- **Optional**: **Docker Desktop** if you want to run against **PostgreSQL 16 + `pgvector`**

## Quick Start (Local — Zero External Services)

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/Madhan-Koka/enterprise-knowledge-pipeline.git
cd enterprise-knowledge-pipeline
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Windows (CMD):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 2. Install the package

Installing in editable mode (`-e .`) sets up imports and the `ekp` CLI automatically—no manual `PYTHONPATH` needed:

```bash
pip install -e .
```

### 3. (Optional) Configure environment variables

Copy `.env.example` to `.env` if you want to customize settings (defaults work out of the box with local SQLite):

- **Windows (PowerShell / CMD):**
  ```powershell
  copy .env.example .env
  ```
- **macOS / Linux:**
  ```bash
  cp .env.example .env
  ```

### 4. Initialize the database & load sample documents

```bash
ekp init-db
ekp ingest data/sample_docs --source enterprise-docs
```

*(You can also run `python -m knowledge_pipeline.cli ...` instead of `ekp ...`.)*

### 5. Start the Web UI & REST API

```bash
uvicorn knowledge_pipeline.api:app --reload
```

Open in your browser:
- **DocSearch Web UI:** http://localhost:8000/
- **Swagger API Docs:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health

### 6. Try the CLI (Optional)

```bash
# Hybrid search returning source-grounded citations
ekp query "What is the SEV-1 escalation SLA?" --mode hybrid --top-k 3

# View source coverage, latency percentiles, and top-cited documents
ekp stats
```

## Production Run (Docker + PostgreSQL 16 + `pgvector`)

```bash
docker compose up --build
```

Docker Compose starts `pgvector/pgvector:pg16` + the FastAPI container and automatically initializes [sql/001_init_schema.sql](sql/001_init_schema.sql) with:
- `vector` & `pgcrypto` extensions
- `sources`, `ingestion_runs`, `documents`, `document_chunks`, and `query_history` tables
- Strict `NOT NULL`, `FOREIGN KEY`, `CHECK`, `UNIQUE (source_id, content_hash)`, and `updated_at` triggers
- `HNSW` cosine index (`vector_cosine_ops`, `m = 16`, `ef_construction = 64`) on `document_chunks.embedding`
- `GIN` index on generated weighted `tsvector` column `document_chunks.search_tsv`
- `v_source_ingestion_summary` reporting view

The PostgreSQL database starts empty. Load the sample dataset in a second terminal (or upload files directly at http://localhost:8000/):

```bash
docker compose exec api python -m knowledge_pipeline.cli ingest data/sample_docs --source enterprise-docs
```

## DocSearch Web UI

Served directly from FastAPI at `http://localhost:8000/` with zero frontend build step:
- **Search** — Ask questions with source-grounded answers, clickable `[1]`/`[2]` citations, example prompts, and collapsible options (Hybrid / Vector / Keyword, Top K, file type filter).
- **Upload** — Drag-and-drop single-file upload (`.pdf`, `.docx`, `.md`, `.txt`, `.html`, `.json`, `.csv`), PII-redaction toggle, duplicate SHA-256 detection, and collapsible batch folder import.
- **Files** — Browse indexed documents, click any file to read its extracted sections, or delete it (cascades chunks & indexes). Includes light/dark theme toggle.

## Configuration Reference

| Variable | Default | Description |
| --- | --- | --- |
| `DATABASE_URL` | `sqlite:///./data/knowledge_pipeline.db` | Set to `postgresql://user:pass@host:5432/db` for PostgreSQL + `pgvector` |
| `EMBEDDING_PROVIDER` | `local` | `local` (zero-dep 384-dim), `openai`, or `sentence-transformers` |
| `EMBEDDING_DIM` | `384` | Vector dimension (must match pgvector column dimension) |
| `CHUNK_SIZE_WORDS` | `180` | Target words per chunk |
| `CHUNK_OVERLAP_WORDS` | `35` | Word overlap between adjacent chunks |
| `REDACT_PII` | `true` | Redact emails, phone numbers, and SSNs before chunking/indexing |
| `MAX_UPLOAD_MB` | `25` | Maximum upload file size for `/api/v1/ingest/upload` |
| `OPENAI_API_KEY` | *(unset)* | Required only when `EMBEDDING_PROVIDER=openai` |

To use PostgreSQL outside Docker, install Postgres extras: `pip install -r requirements-postgres.txt`.
To use neural embeddings locally: `pip install -e ".[ml]"`.

## Key REST Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | DocSearch Web UI |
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
# Built-in unittest (no extra dev dependencies)
python -m unittest discover -s tests -v

# Or with pytest
pip install -e ".[dev]"
pytest -v
```

## Project Structure

```text
enterprise-knowledge-pipeline/
├── sql/
│   ├── 001_init_schema.sql       # PostgreSQL 16 + pgvector DDL, constraints, triggers, HNSW & GIN indexes
│   └── 002_analytics_queries.sql # Hybrid RRF SQL query, health/dedup metrics, latency percentiles, audit checks
├── data/sample_docs/             # Sample enterprise corpus (md, txt, html, json, csv)
├── src/knowledge_pipeline/
│   ├── static/                   # DocSearch Web UI (index.html, styles.css, app.js)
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
│   ├── api.py                    # FastAPI REST service & static UI hosting
│   └── cli.py                    # CLI (`ekp`)
├── tests/                        # Unit + integration + REST API tests
├── .env.example
├── Dockerfile
└── docker-compose.yml            # pgvector/pgvector:pg16 + FastAPI container
```

## Troubleshooting

- **`ModuleNotFoundError: No module named 'knowledge_pipeline'`** — Run `pip install -e .` from the repo root (or prefix commands with `PYTHONPATH=src`).
- **Port `8000` already in use** — Stop the existing process or run on another port: `uvicorn knowledge_pipeline.api:app --port 8001`.
- **Docker DB appears empty** — Run the `docker compose exec api python -m knowledge_pipeline.cli ingest data/sample_docs --source enterprise-docs` command or upload files in the UI.
- **PowerShell blocks `Activate.ps1`** — Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\python.exe` directly.

"""Domain dataclasses and Pydantic API schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

SourceType = Literal[
    "local_fs",
    "api_upload",
    "s3",
    "sharepoint",
    "confluence",
    "web",
    "database",
]
TriggerType = Literal["manual", "api_upload", "scheduled", "backfill"]
RunStatus = Literal["running", "completed", "partial", "failed"]
DocumentStatus = Literal["pending", "indexed", "failed", "archived"]
RetrievalMode = Literal["vector", "keyword", "hybrid"]


# ---------------------------------------------------------------------------
# Internal ETL domain objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtractedDocument:
    """Raw text and metadata extracted from an unstructured source artifact."""

    external_key: str
    title: str
    file_name: str
    file_extension: str
    mime_type: str
    raw_text: str
    byte_size: int
    raw_uri: str | None = None
    language: str = "en"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CleanedDocument:
    """Normalized, deduplication-hashed, and optionally PII-redacted text."""

    text: str
    content_hash: str
    char_count: int
    word_count: int
    pii_redacted: bool
    redaction_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class TextChunk:
    """Deterministic text chunk retaining provenance offsets and section title."""

    chunk_index: int
    content: str
    content_hash: str
    start_char: int
    end_char: int
    word_count: int
    section_heading: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievedChunk:
    """Scored chunk returned from vector, keyword, or hybrid search."""

    chunk_id: str
    document_id: str
    document_title: str
    file_name: str
    raw_uri: str | None
    source_name: str
    source_type: str
    chunk_index: int
    section_heading: str | None
    start_char: int
    end_char: int
    content: str
    document_metadata: dict[str, Any]
    vector_score: float
    keyword_score: float
    rrf_score: float


# ---------------------------------------------------------------------------
# REST API schemas
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str
    backend: str
    embedding_model: str
    embedding_dim: int
    database_ready: bool
    total_sources: int
    total_documents: int
    total_chunks: int


class SourceCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    source_type: SourceType = "local_fs"
    uri_or_path: str | None = None
    owner: str = Field(default="data-engineering", min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceResponse(BaseModel):
    id: str
    name: str
    source_type: str
    uri_or_path: str | None
    owner: str
    description: str
    is_active: bool
    metadata: dict[str, Any]
    created_at: str
    updated_at: str


class IngestionDirectoryRequest(BaseModel):
    directory_path: str = Field(..., min_length=1)
    source_name: str = Field(default="enterprise-docs", min_length=2, max_length=120)
    recursive: bool = True
    trigger_type: TriggerType = "manual"
    redact_pii: bool | None = None
    chunk_size_words: int | None = Field(default=None, ge=10, le=2000)
    chunk_overlap_words: int | None = Field(default=None, ge=0, le=1000)


class IngestionRunResponse(BaseModel):
    id: str
    source_id: str
    source_name: str | None = None
    trigger_type: str
    status: str
    started_at: str
    finished_at: str | None
    docs_discovered: int
    docs_processed: int
    docs_skipped: int
    docs_failed: int
    chunks_created: int
    error_summary: str | None
    metadata: dict[str, Any]


class DocumentResponse(BaseModel):
    id: str
    source_id: str
    source_name: str | None = None
    ingestion_run_id: str | None
    external_key: str
    title: str
    file_name: str
    file_extension: str
    mime_type: str
    raw_uri: str | None
    content_hash: str
    byte_size: int
    char_count: int
    word_count: int
    chunk_count: int
    language: str
    version: int
    status: str
    pii_redacted: bool
    metadata: dict[str, Any]
    ingested_at: str
    updated_at: str


class DocumentListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[DocumentResponse]


class DocumentDetailResponse(DocumentResponse):
    chunks: list[dict[str, Any]] = Field(default_factory=list)


class QueryFilters(BaseModel):
    source_name: str | None = None
    file_extension: str | None = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=25)
    filters: QueryFilters = Field(default_factory=QueryFilters)
    user_id: str | None = Field(default=None, max_length=120)


class CitationResponse(BaseModel):
    citation_id: int
    chunk_id: str
    document_id: str
    document_title: str
    source_name: str
    file_name: str
    raw_uri: str | None
    chunk_index: int
    section_heading: str | None
    start_char: int
    end_char: int
    excerpt: str
    vector_score: float
    keyword_score: float
    rrf_score: float


class QueryResponse(BaseModel):
    query_id: str
    query: str
    mode: RetrievalMode
    top_k: int
    result_count: int
    latency_ms: float
    grounded: bool
    answer: str
    citations: list[CitationResponse]


class QueryHistoryItem(BaseModel):
    id: str
    query_text: str
    retrieval_mode: str
    filters: dict[str, Any]
    top_k: int
    result_count: int
    top_score: float | None
    latency_ms: float
    retrieved_chunk_ids: list[str]
    user_id: str | None
    created_at: str


class QueryHistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[QueryHistoryItem]


class AnalyticsOverviewResponse(BaseModel):
    backend: str
    totals: dict[str, Any]
    sources: list[dict[str, Any]]
    latency_by_mode: list[dict[str, Any]]
    top_cited_documents: list[dict[str, Any]]

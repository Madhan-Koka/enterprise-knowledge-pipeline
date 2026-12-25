"""Abstract repository interface enforcing identical contracts across DB backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from knowledge_pipeline.models import (
    CleanedDocument,
    ExtractedDocument,
    RetrievalMode,
    RetrievedChunk,
    TextChunk,
)


class ConflictError(Exception):
    """Raised when attempting to insert a record violating a uniqueness constraint."""


class KnowledgeRepository(ABC):
    """Contract for relational metadata storage, vector indexing, and retrieval."""

    @property
    @abstractmethod
    def backend_name(self) -> str: ...

    @abstractmethod
    def init_schema(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    # Sources
    @abstractmethod
    def create_source(
        self,
        *,
        name: str,
        source_type: str = "local_fs",
        uri_or_path: str | None = None,
        owner: str = "data-engineering",
        description: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def get_source(self, source_id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def get_source_by_name(self, name: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def get_or_create_source(
        self,
        *,
        name: str,
        source_type: str = "local_fs",
        uri_or_path: str | None = None,
        owner: str = "data-engineering",
        description: str = "",
    ) -> dict[str, Any]: ...

    @abstractmethod
    def list_sources(self) -> list[dict[str, Any]]: ...

    # Ingestion runs
    @abstractmethod
    def create_ingestion_run(
        self,
        *,
        source_id: str,
        trigger_type: str = "manual",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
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
    ) -> dict[str, Any]: ...

    @abstractmethod
    def get_ingestion_run(self, run_id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def list_ingestion_runs(self, *, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]: ...

    # Documents & Chunks
    @abstractmethod
    def document_exists_by_hash(self, source_id: str, content_hash: str) -> dict[str, Any] | None: ...

    @abstractmethod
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
    ) -> dict[str, Any]: ...

    @abstractmethod
    def list_documents(
        self,
        *,
        source_name: str | None = None,
        status: str | None = None,
        file_extension: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]: ...

    @abstractmethod
    def get_document(self, document_id: str, *, include_chunks: bool = False) -> dict[str, Any] | None: ...

    @abstractmethod
    def delete_document(self, document_id: str) -> bool: ...

    # Retrieval & Query History
    @abstractmethod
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
    ) -> list[RetrievedChunk]: ...

    @abstractmethod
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
    ) -> dict[str, Any]: ...

    @abstractmethod
    def list_query_history(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[int, list[dict[str, Any]]]: ...

    # Analytics & Health
    @abstractmethod
    def get_counts(self) -> dict[str, int]: ...

    @abstractmethod
    def get_analytics_overview(self) -> dict[str, Any]: ...

"""FastAPI REST service exposing ETL ingestion, document management, and grounded search."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from knowledge_pipeline import __version__
from knowledge_pipeline.config import Settings
from knowledge_pipeline.db import KnowledgeRepository, create_repository
from knowledge_pipeline.db.base import ConflictError
from knowledge_pipeline.embeddings import EmbeddingProvider, create_embedder
from knowledge_pipeline.extractors import is_supported_file
from knowledge_pipeline.models import (
    AnalyticsOverviewResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentResponse,
    HealthResponse,
    IngestionDirectoryRequest,
    IngestionRunResponse,
    QueryHistoryItem,
    QueryHistoryResponse,
    QueryRequest,
    QueryResponse,
    SourceCreateRequest,
    SourceResponse,
)
from knowledge_pipeline.pipeline import IngestionPipeline
from knowledge_pipeline.retrieval import RetrievalService


def _safe_filename(raw_name: str | None) -> str:
    if not raw_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )
    # Strip any directory components to guard against path traversal.
    name = Path(raw_name.replace("\\", "/")).name.strip()
    if not name or name in {".", ".."}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )
    return name


def create_app(
    settings: Settings | None = None,
    *,
    repository: KnowledgeRepository | None = None,
    embedder: EmbeddingProvider | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or Settings.from_env()
    logging.basicConfig(level=getattr(logging, cfg.log_level, logging.INFO))

    repo = repository or create_repository(cfg)
    emb = embedder or create_embedder(cfg)
    pipeline = IngestionPipeline(repository=repo, embedder=emb, settings=cfg)
    retriever = RetrievalService(repository=repo, embedder=emb)
    owns_repo = repository is None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        repo.init_schema()
        yield
        if owns_repo:
            repo.close()

    app = FastAPI(
        title="Enterprise Data Ingestion & Knowledge Pipeline API",
        version=__version__,
        description=(
            "End-to-end Python ETL pipeline with PostgreSQL + pgvector indexing, "
            "hybrid RRF retrieval, source-grounded citations, and query audit telemetry."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.repository = repo
    app.state.embedder = emb
    app.state.pipeline = pipeline
    app.state.retriever = retriever

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/", include_in_schema=False)
        def web_ui() -> FileResponse:
            return FileResponse(static_dir / "index.html")

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check() -> HealthResponse:
        counts = repo.get_counts()
        return HealthResponse(
            status="ok",
            backend=repo.backend_name,
            embedding_model=emb.model_name,
            embedding_dim=emb.dimension,
            database_ready=True,
            total_sources=counts["sources"],
            total_documents=counts["documents"],
            total_chunks=counts["chunks"],
        )

    # ------------------------------------------------------------------
    # Sources
    # ------------------------------------------------------------------
    @app.post(
        "/api/v1/sources",
        response_model=SourceResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["sources"],
    )
    def create_source(payload: SourceCreateRequest) -> SourceResponse:
        try:
            row = repo.create_source(
                name=payload.name,
                source_type=payload.source_type,
                uri_or_path=payload.uri_or_path,
                owner=payload.owner,
                description=payload.description,
                metadata=payload.metadata,
            )
            return SourceResponse(**row)
        except ConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @app.get("/api/v1/sources", response_model=list[SourceResponse], tags=["sources"])
    def list_sources() -> list[SourceResponse]:
        return [SourceResponse(**row) for row in repo.list_sources()]

    @app.get("/api/v1/sources/{source_id}", response_model=SourceResponse, tags=["sources"])
    def get_source(source_id: str) -> SourceResponse:
        row = repo.get_source(source_id)
        if not row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source not found.")
        return SourceResponse(**row)

    # ------------------------------------------------------------------
    # Ingestion ETL
    # ------------------------------------------------------------------
    @app.post(
        "/api/v1/ingest/upload",
        response_model=IngestionRunResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["ingestion"],
    )
    async def ingest_upload(
        file: UploadFile = File(...),
        source_name: str = Form(default="enterprise-docs"),
        redact_pii: bool | None = Form(default=None),
    ) -> IngestionRunResponse:
        safe_name = _safe_filename(file.filename)
        if not is_supported_file(safe_name):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported file type for '{safe_name}'.",
            )

        max_bytes = cfg.max_upload_mb * 1024 * 1024
        data = await file.read()
        if not data:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )
        if len(data) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {cfg.max_upload_mb} MB.",
            )

        run = pipeline.ingest_bytes(
            data=data,
            file_name=safe_name,
            source_name=source_name,
            trigger_type="api_upload",
            redact_pii=redact_pii,
        )
        return IngestionRunResponse(**run)

    @app.post(
        "/api/v1/ingest/directory",
        response_model=IngestionRunResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["ingestion"],
    )
    def ingest_directory(payload: IngestionDirectoryRequest) -> IngestionRunResponse:
        if (
            payload.chunk_size_words is not None
            and payload.chunk_overlap_words is not None
            and payload.chunk_overlap_words >= payload.chunk_size_words
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="chunk_overlap_words must be smaller than chunk_size_words.",
            )
        try:
            run = pipeline.ingest_directory(
                directory_path=payload.directory_path,
                source_name=payload.source_name,
                recursive=payload.recursive,
                trigger_type=payload.trigger_type,
                redact_pii=payload.redact_pii,
                chunk_size_words=payload.chunk_size_words,
                chunk_overlap_words=payload.chunk_overlap_words,
            )
            return IngestionRunResponse(**run)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.get("/api/v1/ingest/runs", response_model=list[IngestionRunResponse], tags=["ingestion"])
    def list_ingestion_runs(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> list[IngestionRunResponse]:
        return [IngestionRunResponse(**r) for r in repo.list_ingestion_runs(limit=limit, offset=offset)]

    @app.get("/api/v1/ingest/runs/{run_id}", response_model=IngestionRunResponse, tags=["ingestion"])
    def get_ingestion_run(run_id: str) -> IngestionRunResponse:
        row = repo.get_ingestion_run(run_id)
        if not row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion run not found."
            )
        return IngestionRunResponse(**row)

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------
    @app.get("/api/v1/documents", response_model=DocumentListResponse, tags=["documents"])
    def list_documents(
        source_name: str | None = Query(default=None),
        doc_status: str | None = Query(default=None, alias="status"),
        file_extension: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> DocumentListResponse:
        ext = file_extension.lower() if file_extension else None
        if ext and not ext.startswith("."):
            ext = f".{ext}"
        total, items = repo.list_documents(
            source_name=source_name,
            status=doc_status,
            file_extension=ext,
            limit=limit,
            offset=offset,
        )
        return DocumentListResponse(
            total=total,
            limit=limit,
            offset=offset,
            items=[DocumentResponse(**d) for d in items],
        )

    @app.get(
        "/api/v1/documents/{document_id}",
        response_model=DocumentDetailResponse,
        tags=["documents"],
    )
    def get_document(
        document_id: str,
        include_chunks: bool = Query(default=True),
    ) -> DocumentDetailResponse:
        doc = repo.get_document(document_id, include_chunks=include_chunks)
        if not doc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        return DocumentDetailResponse(**doc)

    @app.delete(
        "/api/v1/documents/{document_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        response_class=Response,
        tags=["documents"],
    )
    def delete_document(document_id: str) -> Response:
        deleted = repo.delete_document(document_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    # ------------------------------------------------------------------
    # Grounded Retrieval & Query History
    # ------------------------------------------------------------------
    @app.post("/api/v1/query", response_model=QueryResponse, tags=["retrieval"])
    def query_knowledge_base(payload: QueryRequest) -> QueryResponse:
        return retriever.query(
            query_text=payload.query,
            mode=payload.mode,
            top_k=payload.top_k,
            source_name=payload.filters.source_name,
            file_extension=payload.filters.file_extension,
            user_id=payload.user_id,
        )

    @app.get("/api/v1/queries/history", response_model=QueryHistoryResponse, tags=["retrieval"])
    def list_query_history(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> QueryHistoryResponse:
        total, items = repo.list_query_history(limit=limit, offset=offset)
        return QueryHistoryResponse(
            total=total,
            limit=limit,
            offset=offset,
            items=[QueryHistoryItem(**item) for item in items],
        )

    # ------------------------------------------------------------------
    # Analytics
    # ------------------------------------------------------------------
    @app.get("/api/v1/analytics/overview", response_model=AnalyticsOverviewResponse, tags=["analytics"])
    def analytics_overview() -> AnalyticsOverviewResponse:
        return AnalyticsOverviewResponse(**repo.get_analytics_overview())

    return app


app = create_app()

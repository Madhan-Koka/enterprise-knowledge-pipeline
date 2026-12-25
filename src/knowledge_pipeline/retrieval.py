"""Source-grounded retrieval service producing cited excerpts and audit logs."""

from __future__ import annotations

import re
import time

from knowledge_pipeline.db.base import KnowledgeRepository
from knowledge_pipeline.embeddings import EmbeddingProvider
from knowledge_pipeline.models import (
    CitationResponse,
    QueryResponse,
    RetrievalMode,
    RetrievedChunk,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def _extract_relevant_excerpt(content: str, query: str, max_chars: int = 360) -> str:
    """Pick the most query-relevant sentence window from a retrieved chunk."""
    cleaned = " ".join(content.split())
    if len(cleaned) <= max_chars:
        return cleaned

    q_tokens = set(_TOKEN_RE.findall(query.lower()))
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(content) if s.strip()]
    if not sentences:
        return cleaned[: max_chars - 3].rstrip() + "..."

    best_idx = 0
    best_score = -1
    for idx, sent in enumerate(sentences):
        s_tokens = set(_TOKEN_RE.findall(sent.lower()))
        overlap = len(q_tokens & s_tokens)
        if overlap > best_score:
            best_score = overlap
            best_idx = idx

    parts = [sentences[best_idx]]
    total_len = len(parts[0])
    if best_idx + 1 < len(sentences) and total_len + 1 + len(sentences[best_idx + 1]) <= max_chars:
        parts.append(sentences[best_idx + 1])
    excerpt = " ".join(parts).strip()
    if len(excerpt) > max_chars:
        excerpt = excerpt[: max_chars - 3].rstrip() + "..."
    return excerpt


def _build_grounded_answer(query: str, citations: list[CitationResponse]) -> str:
    """Build a strictly source-grounded extractive summary with inline citations."""
    if not citations:
        return (
            "No indexed source passages matched your query. Try ingesting more documents "
            "or broadening the query/filters."
        )

    lines = [f"Found {len(citations)} source-grounded passage(s) relevant to \"{query}\":"]
    for cit in citations[:3]:
        section = f" — {cit.section_heading}" if cit.section_heading else ""
        lines.append(
            f"[{cit.citation_id}] {cit.document_title}{section} ({cit.source_name}/{cit.file_name}): "
            f"{cit.excerpt}"
        )
    return "\n".join(lines)


class RetrievalService:
    """Executes vector/keyword/hybrid search, assembles citations, and logs history."""

    def __init__(self, repository: KnowledgeRepository, embedder: EmbeddingProvider) -> None:
        self._repo = repository
        self._embedder = embedder

    def query(
        self,
        *,
        query_text: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        source_name: str | None = None,
        file_extension: str | None = None,
        user_id: str | None = None,
    ) -> QueryResponse:
        t0 = time.perf_counter()
        normalized_ext = file_extension.lower() if file_extension else None
        if normalized_ext and not normalized_ext.startswith("."):
            normalized_ext = f".{normalized_ext}"

        query_embedding = self._embedder.embed_query(query_text)
        hits: list[RetrievedChunk] = self._repo.search_chunks(
            query_text=query_text,
            query_embedding=query_embedding,
            mode=mode,
            top_k=top_k,
            source_name=source_name,
            file_extension=normalized_ext,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        citations = [
            CitationResponse(
                citation_id=idx,
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_title=hit.document_title,
                source_name=hit.source_name,
                file_name=hit.file_name,
                raw_uri=hit.raw_uri,
                chunk_index=hit.chunk_index,
                section_heading=hit.section_heading,
                start_char=hit.start_char,
                end_char=hit.end_char,
                excerpt=_extract_relevant_excerpt(hit.content, query_text),
                vector_score=hit.vector_score,
                keyword_score=hit.keyword_score,
                rrf_score=hit.rrf_score,
            )
            for idx, hit in enumerate(hits, start=1)
        ]

        answer = _build_grounded_answer(query_text, citations)
        top_score = hits[0].rrf_score if hits else None
        filters = {
            k: v
            for k, v in {"source_name": source_name, "file_extension": normalized_ext}.items()
            if v is not None
        }

        logged = self._repo.log_query(
            query_text=query_text,
            query_embedding=query_embedding,
            retrieval_mode=mode,
            filters=filters,
            top_k=top_k,
            result_count=len(citations),
            top_score=top_score,
            latency_ms=latency_ms,
            retrieved_chunk_ids=[c.chunk_id for c in citations],
            user_id=user_id,
        )

        return QueryResponse(
            query_id=logged["id"],
            query=query_text,
            mode=mode,
            top_k=top_k,
            result_count=len(citations),
            latency_ms=round(latency_ms, 3),
            grounded=bool(citations),
            answer=answer,
            citations=citations,
        )

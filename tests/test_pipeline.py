"""End-to-end integration tests for ETL pipeline, dedup, retrieval, and analytics."""

from __future__ import annotations

import unittest
from pathlib import Path

from knowledge_pipeline.config import Settings
from knowledge_pipeline.db.sqlite_repo import SQLiteLocalRepository
from knowledge_pipeline.embeddings import LocalHashedEmbedder
from knowledge_pipeline.pipeline import IngestionPipeline
from knowledge_pipeline.retrieval import RetrievalService

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


class TestPipelineEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(database_url="sqlite:///:memory:", chunk_size_words=120, chunk_overlap_words=25)
        self.repo = SQLiteLocalRepository(":memory:")
        self.repo.init_schema()
        self.embedder = LocalHashedEmbedder(dimension=self.settings.embedding_dim)
        self.pipeline = IngestionPipeline(self.repo, self.embedder, self.settings)
        self.retriever = RetrievalService(self.repo, self.embedder)

    def tearDown(self) -> None:
        self.repo.close()

    def test_directory_ingestion_and_idempotent_dedup(self) -> None:
        run1 = self.pipeline.ingest_directory(directory_path=SAMPLE_DIR, source_name="sample-corp")
        self.assertEqual(run1["status"], "completed")
        self.assertEqual(run1["docs_discovered"], 6)
        self.assertEqual(run1["docs_processed"], 6)
        self.assertEqual(run1["docs_skipped"], 0)
        self.assertEqual(run1["docs_failed"], 0)
        self.assertGreater(run1["chunks_created"], 6)

        # Re-ingesting the same folder skips all 6 duplicates via SHA-256 hash.
        run2 = self.pipeline.ingest_directory(directory_path=SAMPLE_DIR, source_name="sample-corp")
        self.assertEqual(run2["status"], "completed")
        self.assertEqual(run2["docs_processed"], 0)
        self.assertEqual(run2["docs_skipped"], 6)
        self.assertEqual(run2["chunks_created"], 0)

    def test_pii_is_redacted_before_indexing(self) -> None:
        self.pipeline.ingest_directory(directory_path=SAMPLE_DIR, source_name="sample-corp")
        res = self.retriever.query(query_text="database failover escalation contact", mode="hybrid", top_k=5)
        combined = " ".join(c.excerpt for c in res.citations)
        self.assertNotIn("sre-escalation@example.com", combined)
        self.assertNotIn("415-555-0199", combined)

    def test_hybrid_vector_keyword_retrieval_and_filters(self) -> None:
        self.pipeline.ingest_directory(directory_path=SAMPLE_DIR, source_name="sample-corp")

        hybrid = self.retriever.query(query_text="GDPR deletion 30 days pgvector", mode="hybrid", top_k=3)
        self.assertTrue(hybrid.grounded)
        self.assertEqual(hybrid.citations[0].file_name, "data_governance_policy.md")

        vec = self.retriever.query(query_text="TLS 1.3 mutual TLS rate limiting", mode="vector", top_k=3)
        self.assertEqual(vec.citations[0].file_name, "api_security_standards.html")

        kw = self.retriever.query(
            query_text="SEV-1 postmortem 48 hours",
            mode="keyword",
            top_k=3,
            file_extension=".md",
        )
        self.assertTrue(kw.grounded)
        self.assertEqual(kw.citations[0].file_name, "incident_response_runbook.md")

        overview = self.repo.get_analytics_overview()
        self.assertEqual(overview["totals"]["documents"], 6)
        self.assertEqual(overview["totals"]["queries"], 3)
        self.assertTrue(len(overview["top_cited_documents"]) >= 1)

    def test_delete_document_cascades_chunks_and_fts(self) -> None:
        self.pipeline.ingest_directory(directory_path=SAMPLE_DIR, source_name="sample-corp")
        total, docs = self.repo.list_documents()
        self.assertEqual(total, 6)
        before_chunks = self.repo.get_counts()["chunks"]

        target_id = docs[0]["id"]
        target_chunks = docs[0]["chunk_count"]
        self.assertTrue(self.repo.delete_document(target_id))
        self.assertFalse(self.repo.delete_document(target_id))

        after_counts = self.repo.get_counts()
        self.assertEqual(after_counts["documents"], 5)
        self.assertEqual(after_counts["chunks"], before_chunks - target_chunks)


if __name__ == "__main__":
    unittest.main()

"""REST API endpoint tests using FastAPI TestClient."""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from knowledge_pipeline.api import create_app
from knowledge_pipeline.config import Settings
from knowledge_pipeline.db.sqlite_repo import SQLiteLocalRepository
from knowledge_pipeline.embeddings import LocalHashedEmbedder

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


class TestRestAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = Settings(database_url="sqlite:///:memory:")
        self.repo = SQLiteLocalRepository(":memory:")
        self.repo.init_schema()
        self.embedder = LocalHashedEmbedder(dimension=self.cfg.embedding_dim)
        app = create_app(self.cfg, repository=self.repo, embedder=self.embedder)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.repo.close()

    def test_web_ui_served(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/html", resp.headers["content-type"])
        self.assertIn("DocSearch", resp.text)

        css = self.client.get("/static/styles.css")
        self.assertEqual(css.status_code, 200)

        js = self.client.get("/static/app.js")
        self.assertEqual(js.status_code, 200)

    def test_health_and_source_lifecycle(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        created = self.client.post(
            "/api/v1/sources",
            json={"name": "eng-wiki", "source_type": "confluence", "owner": "platform-team"},
        )
        self.assertEqual(created.status_code, 201)
        src_id = created.json()["id"]

        dup = self.client.post("/api/v1/sources", json={"name": "eng-wiki", "source_type": "confluence"})
        self.assertEqual(dup.status_code, 409)

        fetched = self.client.get(f"/api/v1/sources/{src_id}")
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json()["name"], "eng-wiki")

    def test_upload_dedup_and_unsupported_type(self) -> None:
        content = b"# Backup Runbook\n\nVerify nightly PostgreSQL backups and WAL archiving.\n"
        r1 = self.client.post(
            "/api/v1/ingest/upload",
            files={"file": ("backup.md", content, "text/markdown")},
            data={"source_name": "ops-uploads"},
        )
        self.assertEqual(r1.status_code, 201)
        self.assertEqual(r1.json()["docs_processed"], 1)

        r2 = self.client.post(
            "/api/v1/ingest/upload",
            files={"file": ("backup_copy.md", content, "text/markdown")},
            data={"source_name": "ops-uploads"},
        )
        self.assertEqual(r2.status_code, 201)
        self.assertEqual(r2.json()["docs_skipped"], 1)

        bad = self.client.post(
            "/api/v1/ingest/upload",
            files={"file": ("script.exe", b"nope", "application/octet-stream")},
        )
        self.assertEqual(bad.status_code, 415)

    def test_directory_ingest_query_history_and_analytics(self) -> None:
        ing = self.client.post(
            "/api/v1/ingest/directory",
            json={"directory_path": str(SAMPLE_DIR), "source_name": "enterprise-docs"},
        )
        self.assertEqual(ing.status_code, 201)
        self.assertEqual(ing.json()["docs_processed"], 6)

        docs = self.client.get("/api/v1/documents?file_extension=md")
        self.assertEqual(docs.status_code, 200)
        self.assertEqual(docs.json()["total"], 2)
        doc_id = docs.json()["items"][0]["id"]

        detail = self.client.get(f"/api/v1/documents/{doc_id}")
        self.assertEqual(detail.status_code, 200)
        self.assertGreater(len(detail.json()["chunks"]), 0)

        qry = self.client.post(
            "/api/v1/query",
            json={"query": "What is the SEV-1 escalation SLA?", "mode": "hybrid", "top_k": 3},
        )
        self.assertEqual(qry.status_code, 200)
        body = qry.json()
        self.assertTrue(body["grounded"])
        self.assertIn("[1]", body["answer"])
        self.assertEqual(body["citations"][0]["file_name"], "incident_response_runbook.md")

        hist = self.client.get("/api/v1/queries/history")
        self.assertEqual(hist.status_code, 200)
        self.assertEqual(hist.json()["total"], 1)

        analytics = self.client.get("/api/v1/analytics/overview")
        self.assertEqual(analytics.status_code, 200)
        self.assertEqual(analytics.json()["totals"]["documents"], 6)
        self.assertEqual(analytics.json()["totals"]["queries"], 1)

        deleted = self.client.delete(f"/api/v1/documents/{doc_id}")
        self.assertEqual(deleted.status_code, 204)
        missing = self.client.get(f"/api/v1/documents/{doc_id}")
        self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for deterministic local embedding generation."""

from __future__ import annotations

import unittest

import numpy as np

from knowledge_pipeline.embeddings import LocalHashedEmbedder


class TestEmbeddings(unittest.TestCase):
    def test_deterministic_unit_vectors(self) -> None:
        embedder = LocalHashedEmbedder(dimension=128)
        v1 = embedder.embed_query("PostgreSQL pgvector HNSW cosine similarity")
        v2 = embedder.embed_query("PostgreSQL pgvector HNSW cosine similarity")
        self.assertEqual(len(v1), 128)
        self.assertEqual(v1, v2)
        self.assertAlmostEqual(float(np.linalg.norm(v1)), 1.0, places=5)

    def test_cosine_similarity_prefers_related_text(self) -> None:
        embedder = LocalHashedEmbedder(dimension=384)
        q = np.asarray(embedder.embed_query("database failover replication lag escalation"))
        related = np.asarray(
            embedder.embed_query("escalate database replication lag to SRE during failover")
        )
        unrelated = np.asarray(
            embedder.embed_query("quarterly holiday catering menu desserts beverages")
        )
        sim_related = float(np.dot(q, related))
        sim_unrelated = float(np.dot(q, unrelated))
        self.assertGreater(sim_related, sim_unrelated)

    def test_invalid_dimension_raises(self) -> None:
        with self.assertRaises(ValueError):
            LocalHashedEmbedder(dimension=4)


if __name__ == "__main__":
    unittest.main()

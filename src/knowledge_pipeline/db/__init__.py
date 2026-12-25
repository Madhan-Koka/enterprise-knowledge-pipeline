"""Database repository backends for PostgreSQL+pgvector and local SQLite."""

from knowledge_pipeline.db.base import KnowledgeRepository
from knowledge_pipeline.db.factory import create_repository

__all__ = ["KnowledgeRepository", "create_repository"]

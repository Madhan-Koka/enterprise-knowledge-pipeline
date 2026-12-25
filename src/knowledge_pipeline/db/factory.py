"""Factory selecting the appropriate repository backend from Settings."""

from __future__ import annotations

from knowledge_pipeline.config import Settings
from knowledge_pipeline.db.base import KnowledgeRepository
from knowledge_pipeline.db.sqlite_repo import SQLiteLocalRepository


def create_repository(settings: Settings) -> KnowledgeRepository:
    """Create and return a repository matching `settings.database_url`."""
    if settings.is_postgres:
        from knowledge_pipeline.db.postgres_repo import PostgresVectorRepository

        return PostgresVectorRepository(settings.database_url)
    return SQLiteLocalRepository(settings.sqlite_path)

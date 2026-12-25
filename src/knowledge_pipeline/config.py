"""Environment-driven application settings."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_origins(value: str | None) -> list[str]:
    if not value or value.strip() == "*":
        return ["*"]
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration loaded from environment variables."""

    database_url: str = "sqlite:///./data/knowledge_pipeline.db"
    chunk_size_words: int = 180
    chunk_overlap_words: int = 35
    redact_pii: bool = True
    default_source_name: str = "enterprise-docs"
    max_upload_mb: int = 25
    embedding_provider: str = "local"
    embedding_dim: int = 384
    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    openai_base_url: str = "https://api.openai.com/v1"
    sentence_transformer_model: str = "all-MiniLM-L6-v2"
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if self.chunk_size_words < 10:
            raise ValueError("chunk_size_words must be >= 10")
        if self.chunk_overlap_words < 0 or self.chunk_overlap_words >= self.chunk_size_words:
            raise ValueError("chunk_overlap_words must be >= 0 and < chunk_size_words")
        if self.embedding_dim < 8:
            raise ValueError("embedding_dim must be >= 8")
        if self.max_upload_mb < 1:
            raise ValueError("max_upload_mb must be >= 1")

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith(("postgresql://", "postgres://"))

    @property
    def sqlite_path(self) -> Path:
        prefix = "sqlite:///"
        if not self.database_url.startswith(prefix):
            raise ValueError(f"Not a SQLite URL: {self.database_url}")
        raw_path = self.database_url[len(prefix) :]
        if raw_path == ":memory:":
            return Path(":memory:")
        return Path(raw_path)

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        """Load settings from environment variables (and optional .env file)."""
        load_dotenv(dotenv_path=env_file, override=False)
        return cls(
            database_url=os.getenv("DATABASE_URL", "sqlite:///./data/knowledge_pipeline.db"),
            chunk_size_words=int(os.getenv("CHUNK_SIZE_WORDS", "180")),
            chunk_overlap_words=int(os.getenv("CHUNK_OVERLAP_WORDS", "35")),
            redact_pii=_parse_bool(os.getenv("REDACT_PII"), True),
            default_source_name=os.getenv("DEFAULT_SOURCE_NAME", "enterprise-docs"),
            max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "25")),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", "local").strip().lower(),
            embedding_dim=int(os.getenv("EMBEDDING_DIM", "384")),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            sentence_transformer_model=os.getenv("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2"),
            cors_origins=_parse_origins(os.getenv("CORS_ORIGINS")),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )

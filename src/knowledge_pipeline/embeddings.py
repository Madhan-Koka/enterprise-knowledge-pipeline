"""Pluggable dense embedding providers with a zero-dependency local default."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections import Counter

import httpx
import numpy as np

from knowledge_pipeline.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*")
_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    """Deterministic signed feature hashing via BLAKE2b."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little", signed=False)
    bucket = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return bucket, sign


def _extract_features(text: str) -> Counter[str]:
    """Extract word unigrams, bigrams, and compact char 4-grams for semantic robustness."""
    tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP_WORDS and len(t) > 1]
    features: Counter[str] = Counter()
    for tok in tokens:
        features[f"w:{tok}"] += 1.0
        # Light stemming prefix improves recall across inflections (e.g. indexing/indexed).
        if len(tok) >= 5:
            features[f"s:{tok[:5]}"] += 0.6
        if len(tok) >= 4:
            for i in range(len(tok) - 3):
                features[f"c:{tok[i:i+4]}"] += 0.25
    for i in range(len(tokens) - 1):
        features[f"b:{tokens[i]}_{tokens[i + 1]}"] += 0.8
    return features


class EmbeddingProvider(ABC):
    """Abstract interface for text embedding generators."""

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


class LocalHashedEmbedder(EmbeddingProvider):
    """Deterministic, zero-dependency L2-normalized feature-hashing embedder.

    Uses signed BLAKE2b hashing over word unigrams, stem prefixes, bigrams, and
    character 4-grams with sublinear TF scaling. Suitable for offline development,
    deterministic unit tests, and fast pgvector indexing without external API keys.
    """

    def __init__(self, dimension: int = 384) -> None:
        if dimension < 8:
            raise ValueError("dimension must be >= 8")
        self._dim = dimension

    @property
    def model_name(self) -> str:
        return f"local-hashed-v1-{self._dim}"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = np.zeros(self._dim, dtype=np.float32)
            feats = _extract_features(text)
            for feat, raw_weight in feats.items():
                bucket, sign = _hash_feature(feat, self._dim)
                # Sublinear TF damping prevents repeated terms from dominating.
                vec[bucket] += sign * (1.0 + math.log(raw_weight))
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            vectors.append(vec.tolist())
        return vectors


class OpenAIEmbedder(EmbeddingProvider):
    """OpenAI-compatible REST embedding provider using httpx."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dimension: int = 384,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dim = dimension
        self._timeout = timeout_seconds

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self._base_url}/embeddings"
        payload: dict[str, object] = {
            "model": self._model,
            "input": texts,
            "dimensions": self._dim,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self._timeout) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()["data"]
        data.sort(key=lambda item: item["index"])
        return [item["embedding"] for item in data]


class SentenceTransformerEmbedder(EmbeddingProvider):
    """Optional local neural embedder backed by sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Install with: pip install '.[ml]'"
            ) from exc
        self._model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return [row.astype(float).tolist() for row in embeddings]


def create_embedder(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured embedding provider."""
    provider = settings.embedding_provider
    if provider == "local":
        return LocalHashedEmbedder(dimension=settings.embedding_dim)
    if provider == "openai":
        return OpenAIEmbedder(
            api_key=settings.openai_api_key or "",
            model=settings.openai_embedding_model,
            base_url=settings.openai_base_url,
            dimension=settings.embedding_dim,
        )
    if provider in {"sentence-transformers", "sentence_transformers", "st"}:
        return SentenceTransformerEmbedder(model_name=settings.sentence_transformer_model)
    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER '{provider}'. Choose: local, openai, sentence-transformers."
    )

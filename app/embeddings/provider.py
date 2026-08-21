"""Embedding provider interface plus a local multilingual sentence-transformers
implementation.

`intfloat/multilingual-e5-small` is the default: it is trained for
cross-lingual retrieval (including Hindi), runs fully offline/local (no API
key, no per-query network latency), and is small enough to keep both indexing
throughput and query-time embedding latency low -- important given the
end-to-end latency budget in section 15 of the brief. Swap models by setting
EMBEDDING_MODEL; nothing else in the codebase depends on this choice because
retrieval, chunking and generation only see the `EmbeddingProvider` interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache

import numpy as np

from app.core.config import settings


class EmbeddingProvider(ABC):
    """Swappable embedding backend. Callers never depend on the concrete model."""

    dimension: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Batch-embed passages/chunks for indexing. Returns (N, dim) float32."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query at request time. Returns (dim,) float32."""


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Local, precomputed-and-persisted embeddings via sentence-transformers.

    E5-family models expect a "query: " / "passage: " instruction prefix to
    get their trained asymmetric retrieval behavior -- omitting it measurably
    hurts recall for this model family, so it is applied here rather than left
    to callers.
    """

    _DOC_PREFIX = "passage: "
    _QUERY_PREFIX = "query: "

    def __init__(self, model_name: str | None = None, batch_size: int | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or settings.embedding_model
        self.batch_size = batch_size or settings.embedding_batch_size
        self._model = SentenceTransformer(self.model_name, device="cpu")
        self.dimension = self._model.get_embedding_dimension()
        self._uses_e5_prefix = "e5" in self.model_name.lower()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        prefixed = [self._DOC_PREFIX + t if self._uses_e5_prefix else t for t in texts]
        embeddings = self._model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=True,  # cosine similarity via inner product downstream
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        prefixed = self._QUERY_PREFIX + text if self._uses_e5_prefix else text
        embedding = self._model.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]
        return embedding.astype(np.float32)


@lru_cache(maxsize=1)
def get_embedding_provider() -> EmbeddingProvider:
    """Process-wide singleton so the model is loaded once and stays warm
    (see section 15: "warm model instances" as a latency optimization).
    """
    return SentenceTransformerEmbeddingProvider()

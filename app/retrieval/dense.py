"""Persistent FAISS-backed dense vector store.

FAISS was chosen over Qdrant/Chroma for this deployment: it's an in-process
library (no server/socket round-trip), which matters directly for the <200ms
latency budget, and a flat inner-product index gives exact (non-approximate)
nearest-neighbor search at the corpus sizes this project operates at
(tens of thousands of chunks) with sub-millisecond query time. See
scripts/benchmark_latency.py for the measured numbers this claim rests on.

This module is the only place that touches the `faiss` API -- everything else
talks to it through `search()` / `RetrievedChunk`, so swapping the backend
later (e.g. to Qdrant for horizontal scale) never touches retrieval callers.
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from app.core.config import settings
from app.core.logging import get_logger
from app.embeddings.provider import EmbeddingProvider
from app.schemas.models import Chunk, RetrievedChunk

logger = get_logger(__name__)


class DenseVectorStore:
    def __init__(self, index_dir: Path | None = None):
        self.index_dir = index_dir or settings.vector_db_path
        self._index: faiss.Index | None = None
        self._chunks: list[Chunk] = []

    # -- build / persist -----------------------------------------------

    def build(self, chunks: list[Chunk], embedder: EmbeddingProvider, batch_size: int = 256) -> None:
        if not chunks:
            raise ValueError("Cannot build an index from zero chunks")

        embeddings = np.zeros((len(chunks), embedder.dimension), dtype=np.float32)
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            embeddings[start : start + len(batch)] = embedder.embed_documents([c.text for c in batch])

        index = faiss.IndexFlatIP(embedder.dimension)
        index.add(embeddings)

        self._index = index
        self._chunks = chunks
        logger.info("Built dense index", extra={"num_chunks": len(chunks), "dim": embedder.dimension})

    def save(self, subdir: str) -> None:
        if self._index is None:
            raise RuntimeError("No index built yet")
        out_dir = self.index_dir / subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(out_dir / "dense.faiss"))
        with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in self._chunks:
                f.write(chunk.model_dump_json() + "\n")
        logger.info("Persisted dense index", extra={"path": str(out_dir)})

    # -- load / search ----------------------------------------------------

    def load(self, subdir: str) -> None:
        in_dir = self.index_dir / subdir
        index_path, chunks_path = in_dir / "dense.faiss", in_dir / "chunks.jsonl"
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"No dense index found at {in_dir}. Run scripts/build_index.py first.")
        self._index = faiss.read_index(str(index_path))
        self._chunks = []
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                self._chunks.append(Chunk.model_validate_json(line))
        logger.info("Loaded dense index", extra={"path": str(in_dir), "num_chunks": len(self._chunks)})

    @property
    def is_loaded(self) -> bool:
        return self._index is not None

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[RetrievedChunk]:
        if self._index is None:
            raise RuntimeError("Index not loaded -- call load() or build() first")
        query = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self._index.search(query, min(top_k, len(self._chunks)))
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self._chunks[idx]
            results.append(RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=float(score),  # cosine similarity in [-1, 1], normalized vectors
                metadata=chunk.model_dump(),
            ))
        return results

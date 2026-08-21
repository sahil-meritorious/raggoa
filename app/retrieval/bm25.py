"""Persistent BM25 lexical retriever -- the exact-term-match complement to
dense retrieval. Embeddings miss rare proper nouns, numbers and exact phrase
matches that BM25 catches directly, which is why hybrid.py fuses both rather
than relying on dense similarity alone.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.models import Chunk, RetrievedChunk

logger = get_logger(__name__)

# Splits on whitespace and strips punctuation, working for both Devanagari
# and Latin scripts without a language-specific tokenizer/model dependency.
_TOKEN_RE = re.compile(r"[\wऀ-ॿ]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class BM25Store:
    def __init__(self, index_dir: Path | None = None):
        self.index_dir = index_dir or settings.vector_db_path
        self._bm25: BM25Okapi | None = None
        self._chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build a BM25 index from zero chunks")
        tokenized_corpus = [tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._chunks = chunks
        logger.info("Built BM25 index", extra={"num_chunks": len(chunks)})

    def save(self, subdir: str) -> None:
        if self._bm25 is None:
            raise RuntimeError("No index built yet")
        out_dir = self.index_dir / subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "bm25.pkl").open("wb") as f:
            pickle.dump(self._bm25, f)
        # chunks.jsonl is shared with the dense store when built together via
        # scripts/build_index.py; write it here too so bm25-only builds work standalone.
        chunks_path = out_dir / "chunks.jsonl"
        if not chunks_path.exists():
            with chunks_path.open("w", encoding="utf-8") as f:
                for chunk in self._chunks:
                    f.write(chunk.model_dump_json() + "\n")
        logger.info("Persisted BM25 index", extra={"path": str(out_dir)})

    def load(self, subdir: str) -> None:
        in_dir = self.index_dir / subdir
        bm25_path, chunks_path = in_dir / "bm25.pkl", in_dir / "chunks.jsonl"
        if not bm25_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"No BM25 index found at {in_dir}. Run scripts/build_index.py first.")
        with bm25_path.open("rb") as f:
            self._bm25 = pickle.load(f)
        self._chunks = []
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                self._chunks.append(Chunk.model_validate_json(line))
        logger.info("Loaded BM25 index", extra={"path": str(in_dir), "num_chunks": len(self._chunks)})

    @property
    def is_loaded(self) -> bool:
        return self._bm25 is not None

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if self._bm25 is None:
            raise RuntimeError("Index not loaded -- call load() or build() first")
        scores = self._bm25.get_scores(tokenize(query))
        top_indices = scores.argsort()[::-1][:top_k]
        results: list[RetrievedChunk] = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            chunk = self._chunks[idx]
            results.append(RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=float(scores[idx]),
                metadata=chunk.model_dump(),
            ))
        return results

"""Hybrid retrieval: fuse dense and BM25 rankings via Reciprocal Rank Fusion (RRF).

RRF is used instead of a weighted score blend because dense cosine similarity
and BM25 scores live on incomparable scales -- RRF only needs each list's
*rank order*, sidestepping score normalization entirely:

    rrf_score(chunk) = sum( 1 / (rrf_k + rank_in_list) )  over every list the chunk appears in

The retriever exposes a single `retriever.search(query, top_k, mode=...)`
entry point (section 6/7 of the brief) so callers never see FAISS/BM25/RRF
details -- only `RetrievedChunk` results.
"""

from __future__ import annotations

from app.core.config import settings
from app.core.logging import get_logger
from app.embeddings.provider import EmbeddingProvider, get_embedding_provider
from app.retrieval.bm25 import BM25Store
from app.retrieval.dense import DenseVectorStore
from app.schemas.models import RetrievalMode, RetrievedChunk

logger = get_logger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    k: int | None = None,
) -> list[RetrievedChunk]:
    k = k if k is not None else settings.rrf_k
    fused_scores: dict[str, float] = {}
    chunk_by_id: dict[str, RetrievedChunk] = {}

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list):
            fused_scores[item.chunk_id] = fused_scores.get(item.chunk_id, 0.0) + 1.0 / (k + rank + 1)
            chunk_by_id.setdefault(item.chunk_id, item)

    ordered_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)
    fused: list[RetrievedChunk] = []
    for cid in ordered_ids:
        base = chunk_by_id[cid]
        fused.append(RetrievedChunk(
            chunk_id=cid, text=base.text, score=fused_scores[cid], metadata=base.metadata,
        ))
    return fused


class HybridRetriever:
    """Owns both underlying stores and exposes the single retrieval entry point."""

    def __init__(self, embedder: EmbeddingProvider | None = None, index_dir=None):
        self.embedder = embedder or get_embedding_provider()
        self.dense = DenseVectorStore(index_dir=index_dir)
        self.bm25 = BM25Store(index_dir=index_dir)

    def load(self, subdir: str) -> None:
        self.dense.load(subdir)
        self.bm25.load(subdir)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        candidate_multiplier: int = 3,
    ) -> list[RetrievedChunk]:
        """Retrieve chunks for `query`. `candidate_multiplier` widens the pool each
        sub-retriever contributes before fusion truncates to `top_k`, so RRF has
        enough candidates to actually re-rank rather than just intersecting.
        """
        top_k = top_k or settings.top_k
        candidate_k = top_k * candidate_multiplier

        if mode == RetrievalMode.DENSE:
            query_emb = self.embedder.embed_query(query)
            return self.dense.search(query_emb, top_k)

        if mode == RetrievalMode.BM25:
            return self.bm25.search(query, top_k)

        # hybrid
        query_emb = self.embedder.embed_query(query)
        dense_results = self.dense.search(query_emb, candidate_k)
        bm25_results = self.bm25.search(query, candidate_k)
        fused = reciprocal_rank_fusion([dense_results, bm25_results])
        return fused[:top_k]

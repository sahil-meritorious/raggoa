"""Optional cross-encoder reranking stage.

`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` is trained on mMARCO (the
multilingual MS MARCO passage-ranking task), which makes it a strong match
for this dataset specifically -- it was trained on the same task, over a
sibling of the same source corpus, in a multilingual setting that includes
Hindi. Reranking is deliberately a distinct stage from retrieval so it can be
toggled or budget-limited independently (see `settings.enable_reranker`,
`settings.reranker_latency_budget_ms`, and scripts/benchmark_latency.py which
measures whether it's worth its cost in this environment).
"""

from __future__ import annotations

import time
from functools import lru_cache

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.models import RetrievedChunk

logger = get_logger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str | None = None):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name or settings.reranker_model
        self._model = CrossEncoder(self.model_name, device="cpu")

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> tuple[list[RetrievedChunk], float]:
        """Returns (reranked results, elapsed_ms). Caller decides whether to use
        the reranked list or fall back to the input order based on elapsed_ms
        vs. `settings.reranker_latency_budget_ms`.
        """
        if not candidates:
            return [], 0.0

        start = time.perf_counter()
        pairs = [(query, c.text) for c in candidates]
        scores = self._model.predict(pairs)
        elapsed_ms = (time.perf_counter() - start) * 1000

        scored = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
        reranked = [
            RetrievedChunk(chunk_id=c.chunk_id, text=c.text, score=float(s), metadata=c.metadata)
            for c, s in scored[:top_k]
        ]
        logger.info("Reranked candidates", extra={
            "num_candidates": len(candidates), "elapsed_ms": round(elapsed_ms, 2),
        })
        return reranked, elapsed_ms


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoderReranker:
    """Process-wide singleton, kept warm like the embedding model."""
    return CrossEncoderReranker()

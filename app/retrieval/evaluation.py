"""Retrieval quality metrics shared by scripts/evaluate_retrieval.py and
scripts/compare_chunking.py.

Evaluation methodology: each indexed document's own query is used as an eval
query against the *full* pooled corpus built from all indexed documents'
passages (not just that document's own passages). This mirrors how MS MARCO
passage-ranking evaluation works -- for a query, does the retriever surface
that query's gold (`is_selected=True`) passage ahead of every other
document's distractor passages? A chunk only counts as relevant to a query if
it both came from that query's own document AND was chunked from a passage
the dataset itself marked `is_selected=True`.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.retrieval.hybrid import HybridRetriever
from app.schemas.models import NormalizedDocument, RetrievalMode, RetrievedChunk


@dataclass
class RetrievalMetrics:
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    context_precision_at_5: float
    num_queries: int
    mode: str


def _is_relevant(chunk: RetrievedChunk, gold_doc_id: str) -> bool:
    return chunk.metadata.get("doc_id") == gold_doc_id and bool(chunk.metadata.get("is_selected_passage"))


def _first_relevant_rank(results: list[RetrievedChunk], gold_doc_id: str) -> int | None:
    for rank, chunk in enumerate(results, start=1):
        if _is_relevant(chunk, gold_doc_id):
            return rank
    return None


def evaluate_retrieval(
    retriever: HybridRetriever,
    eval_docs: list[NormalizedDocument],
    mode: RetrievalMode,
    top_k: int = 10,
) -> RetrievalMetrics:
    hits_at = {1: 0, 5: 0, 10: 0}
    reciprocal_ranks: list[float] = []
    precision_at_5: list[float] = []
    evaluated = 0

    for doc in eval_docs:
        if not any(p.is_selected for p in doc.passages):
            continue  # nothing to measure recall against for this query
        evaluated += 1

        results = retriever.search(doc.query, top_k=top_k, mode=mode)
        rank = _first_relevant_rank(results, doc.doc_id)

        for k in hits_at:
            if rank is not None and rank <= k:
                hits_at[k] += 1
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

        top5 = results[:5]
        relevant_in_top5 = sum(1 for c in top5 if _is_relevant(c, doc.doc_id))
        precision_at_5.append(relevant_in_top5 / len(top5) if top5 else 0.0)

    if evaluated == 0:
        return RetrievalMetrics(0, 0, 0, 0, 0, 0, mode.value)

    return RetrievalMetrics(
        recall_at_1=hits_at[1] / evaluated,
        recall_at_5=hits_at[5] / evaluated,
        recall_at_10=hits_at[10] / evaluated,
        mrr=sum(reciprocal_ranks) / evaluated,
        context_precision_at_5=sum(precision_at_5) / evaluated,
        num_queries=evaluated,
        mode=mode.value,
    )

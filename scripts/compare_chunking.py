"""Compare the three chunking strategies (fixed / sentence / semantic) on
retrieval recall, context precision, latency, index size and duplicate rate,
then recommend the best strategy based on the measured numbers (section 4).

Builds each strategy into its own `compare_<strategy>` index directory so it
never touches the production index built by scripts/build_index.py.

Usage:
    python scripts/compare_chunking.py --max-rows 150
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chunking.metadata import build_chunker  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.core.logging import configure_logging, get_logger  # noqa: E402
from app.embeddings.provider import get_embedding_provider  # noqa: E402
from app.ingestion.normalize import load_normalized_documents  # noqa: E402
from app.retrieval.bm25 import BM25Store  # noqa: E402
from app.retrieval.dense import DenseVectorStore  # noqa: E402
from app.retrieval.evaluation import evaluate_retrieval  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402
from app.schemas.models import RetrievalMode  # noqa: E402

configure_logging()
logger = get_logger("compare_chunking")

RESULTS_PATH = Path(__file__).resolve().parent.parent / "data" / "chunking_comparison.json"
STRATEGIES = ["fixed", "sentence", "semantic"]


def _dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.glob("*") if f.is_file()) / (1024 * 1024)


def evaluate_strategy(strategy: str, docs, language: str, top_k: int) -> dict:
    subdir = f"compare_{strategy}"

    t0 = time.perf_counter()
    chunker = build_chunker(strategy)
    chunks = []
    for doc in docs:
        chunks.extend(chunker.chunk_document(doc))
    chunk_time_s = time.perf_counter() - t0

    unique_texts = {c.text for c in chunks}
    duplicate_rate = 1 - (len(unique_texts) / len(chunks)) if chunks else 0.0

    embedder = get_embedding_provider()
    t1 = time.perf_counter()
    dense_store = DenseVectorStore()
    dense_store.build(chunks, embedder)
    embed_time_s = time.perf_counter() - t1

    bm25_store = BM25Store()
    bm25_store.build(chunks)

    dense_store.save(subdir)
    bm25_store.save(subdir)
    index_size_mb = _dir_size_mb(settings.vector_db_path / subdir)

    retriever = HybridRetriever(embedder=embedder)
    retriever.load(subdir)

    t2 = time.perf_counter()
    metrics = evaluate_retrieval(retriever, docs, RetrievalMode.HYBRID, top_k=top_k)
    retrieval_eval_s = time.perf_counter() - t2
    avg_latency_ms = retrieval_eval_s / max(metrics.num_queries, 1) * 1000

    return {
        "strategy": strategy,
        "num_chunks": len(chunks),
        "chunk_time_s": round(chunk_time_s, 3),
        "embed_time_s": round(embed_time_s, 2),
        "index_size_mb": round(index_size_mb, 2),
        "duplicate_rate": round(duplicate_rate, 4),
        "recall_at_1": round(metrics.recall_at_1, 4),
        "recall_at_5": round(metrics.recall_at_5, 4),
        "recall_at_10": round(metrics.recall_at_10, 4),
        "mrr": round(metrics.mrr, 4),
        "context_precision_at_5": round(metrics.context_precision_at_5, 4),
        "avg_query_latency_ms": round(avg_latency_ms, 2),
    }


def recommend(results: list[dict]) -> str:
    """Pick the strategy with the best recall@5, tie-broken by lower latency.
    Documented here (not hand-picked) so the selection is reproducible from
    whatever numbers this run actually measured.
    """
    return max(results, key=lambda r: (r["recall_at_5"], -r["avg_query_latency_ms"]))["strategy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", default=settings.dataset_language)
    parser.add_argument("--max-rows", type=int, default=150,
                         help="Kept small by default -- semantic chunking embeds every sentence.")
    parser.add_argument("--top-k", type=int, default=settings.top_k)
    parser.add_argument("--out", default=str(RESULTS_PATH))
    args = parser.parse_args()

    docs = list(load_normalized_documents(language=args.language, split="train", max_rows=args.max_rows))
    docs = [d for d in docs if any(p.is_selected for p in d.passages)]
    logger.info("Loaded eval corpus", extra={"num_docs": len(docs)})

    results = []
    for strategy in STRATEGIES:
        logger.info("Evaluating strategy", extra={"strategy": strategy})
        results.append(evaluate_strategy(strategy, docs, args.language, args.top_k))

    best = recommend(results)
    output = {"num_docs": len(docs), "results": results, "recommended_strategy": best}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote chunking comparison", extra={"path": str(out_path), "recommended": best})

    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

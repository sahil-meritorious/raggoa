"""Evaluate retrieval quality (Recall@1/5/10, MRR, context precision) for a
built index, comparing dense-only / BM25-only / hybrid retrieval modes.

See app/retrieval/evaluation.py for the exact methodology. Results are
written to a machine-readable JSON file (section 17).

Usage:
    python scripts/evaluate_retrieval.py --strategy sentence --num-queries 200
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings  # noqa: E402
from app.core.logging import configure_logging, get_logger  # noqa: E402
from app.embeddings.provider import get_embedding_provider  # noqa: E402
from app.ingestion.normalize import load_normalized_documents  # noqa: E402
from app.retrieval.evaluation import evaluate_retrieval  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402
from app.schemas.models import RetrievalMode  # noqa: E402

configure_logging()
logger = get_logger("evaluate_retrieval")

RESULTS_PATH = Path(__file__).resolve().parent.parent / "data" / "retrieval_evaluation.json"


def run(strategy: str, language: str, num_queries: int, top_k: int) -> dict:
    embedder = get_embedding_provider()
    retriever = HybridRetriever(embedder=embedder)
    retriever.load(strategy)

    # Same split/doc set the index was built from -- see app/retrieval/evaluation.py
    # docstring for why eval queries must come from the indexed corpus itself.
    eval_docs = list(load_normalized_documents(language=language, split="train", max_rows=num_queries))
    logger.info("Loaded eval queries", extra={"num_docs": len(eval_docs)})

    results = {}
    for mode in [RetrievalMode.DENSE, RetrievalMode.BM25, RetrievalMode.HYBRID]:
        t0 = time.perf_counter()
        metrics = evaluate_retrieval(retriever, eval_docs, mode, top_k=top_k)
        elapsed_s = time.perf_counter() - t0
        results[mode.value] = {
            **asdict(metrics),
            "eval_time_s": round(elapsed_s, 2),
            "avg_query_latency_ms": round(elapsed_s / max(metrics.num_queries, 1) * 1000, 2),
        }
        logger.info("Evaluated mode", extra=results[mode.value])

    return {"strategy": strategy, "language": language, "top_k": top_k, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", default=settings.chunk_strategy)
    parser.add_argument("--language", default=settings.dataset_language)
    parser.add_argument("--num-queries", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=settings.top_k)
    parser.add_argument("--out", default=str(RESULTS_PATH))
    args = parser.parse_args()

    output = run(args.strategy, args.language, args.num_queries, args.top_k)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote evaluation results", extra={"path": str(out_path)})

    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Benchmark online query latency (STT excluded by default -- see --with-stt)
across >=100 queries, broken down per pipeline component, reporting
P50/P70/P100/mean/min/max (section 16).

This measures ONLINE latency only: query normalization, dense retrieval, BM25
retrieval + RRF fusion, reranking, LLM generation, and grounding guardrails --
run against the pipeline exactly as FastAPI would invoke it (in-process, no
HTTP round-trip overhead added on top). It explicitly excludes OFFLINE
preprocessing (dataset loading, chunking, embedding, index construction),
which is measured separately by scripts/build_index.py's own timing output.

Usage:
    python scripts/benchmark_latency.py --num-queries 100
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings  # noqa: E402
from app.core.logging import configure_logging, get_logger  # noqa: E402
from app.embeddings.provider import get_embedding_provider  # noqa: E402
from app.generation.generator import AnswerGenerator  # noqa: E402
from app.ingestion.normalize import load_normalized_documents  # noqa: E402
from app.orchestration.pipeline import RAGPipeline  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402
from app.retrieval.reranker import get_reranker  # noqa: E402

configure_logging()
logger = get_logger("benchmark_latency")

RESULTS_PATH = Path(__file__).resolve().parent.parent / "data" / "latency_benchmark.json"
COMPONENTS = ["stt_ms", "query_processing_ms", "retrieval_ms", "reranking_ms",
              "generation_ms", "guardrails_ms", "total_ms"]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(int(len(ordered) * pct / 100), len(ordered) - 1)
    return ordered[idx]


def summarize(values: list[float]) -> dict:
    if not values:
        return {"p50": 0, "p70": 0, "p100": 0, "mean": 0, "min": 0, "max": 0}
    return {
        "p50": round(percentile(values, 50), 2),
        "p70": round(percentile(values, 70), 2),
        "p100": round(percentile(values, 100), 2),
        "mean": round(statistics.mean(values), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }


async def run_benchmark(strategy: str, language: str, num_queries: int, disable_cache: bool) -> dict:
    if disable_cache:
        settings.enable_cache = False  # cold-path measurement -- every query hits real retrieval/generation

    embedder = get_embedding_provider()
    retriever = HybridRetriever(embedder=embedder)
    retriever.load(strategy)
    reranker = get_reranker() if settings.enable_reranker else None
    generator = AnswerGenerator()
    pipeline = RAGPipeline(retriever=retriever, generator=generator, stt_provider=None, reranker=reranker)

    # Validation split -- genuinely unseen queries, distinct from what was indexed.
    docs = list(load_normalized_documents(language=language, split="validation", max_rows=num_queries))
    logger.info("Running latency benchmark", extra={"num_queries": len(docs)})

    samples: dict[str, list[float]] = {c: [] for c in COMPONENTS}
    for i, doc in enumerate(docs):
        response = await pipeline.run_text(doc.query)
        for c in COMPONENTS:
            samples[c].append(getattr(response.latency_ms, c))
        if (i + 1) % 20 == 0:
            logger.info("Benchmark progress", extra={"completed": i + 1, "total": len(docs)})

    return {c: summarize(v) for c, v in samples.items()}


def print_table(results: dict) -> None:
    header = f"{'Component':<22} {'P50':>8} {'P70':>8} {'P100':>8} {'Mean':>8} {'Min':>8} {'Max':>8}"
    print(header)
    print("-" * len(header))
    for component, stats in results.items():
        print(f"{component:<22} {stats['p50']:>8} {stats['p70']:>8} {stats['p100']:>8} "
              f"{stats['mean']:>8} {stats['min']:>8} {stats['max']:>8}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", default=settings.chunk_strategy)
    parser.add_argument("--language", default=settings.dataset_language)
    parser.add_argument("--num-queries", type=int, default=100)
    parser.add_argument("--disable-cache", action="store_true", help="Measure cold-path latency only.")
    parser.add_argument("--out", default=str(RESULTS_PATH))
    args = parser.parse_args()

    results = asyncio.run(run_benchmark(args.strategy, args.language, args.num_queries, args.disable_cache))
    print_table(results)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Wrote latency benchmark", extra={"path": str(out_path)})


if __name__ == "__main__":
    main()

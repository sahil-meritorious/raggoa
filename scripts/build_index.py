"""Build and persist the dense + BM25 indexes for a given chunking strategy.

Usage:
    python scripts/build_index.py --strategy sentence --split train --max-rows 6000

This is the offline-preprocessing half of the pipeline (see README latency
docs for the offline/online distinction): dataset loading, chunking,
embedding and index construction all happen here, once, ahead of any query.
"""

from __future__ import annotations

import argparse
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

configure_logging()
logger = get_logger("build_index")


def build(strategy: str, language: str, split: str, max_rows: int | None) -> dict:
    t0 = time.perf_counter()
    docs = list(load_normalized_documents(language=language, split=split, max_rows=max_rows))
    logger.info("Loaded documents", extra={"num_docs": len(docs)})

    chunker = build_chunker(strategy)
    chunks = []
    for doc in docs:
        chunks.extend(chunker.chunk_document(doc))
    chunk_time_s = time.perf_counter() - t0
    logger.info("Chunked documents", extra={"strategy": strategy, "num_chunks": len(chunks),
                                             "chunk_time_s": round(chunk_time_s, 2)})

    embedder = get_embedding_provider()

    t1 = time.perf_counter()
    dense_store = DenseVectorStore()
    dense_store.build(chunks, embedder)
    dense_time_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    bm25_store = BM25Store()
    bm25_store.build(chunks)
    bm25_time_s = time.perf_counter() - t2

    subdir = strategy
    dense_store.save(subdir)
    bm25_store.save(subdir)

    total_time_s = time.perf_counter() - t0
    stats = {
        "strategy": strategy,
        "num_docs": len(docs),
        "num_chunks": len(chunks),
        "chunk_time_s": round(chunk_time_s, 2),
        "dense_embed_time_s": round(dense_time_s, 2),
        "bm25_build_time_s": round(bm25_time_s, 2),
        "total_time_s": round(total_time_s, 2),
        "index_dir": str(settings.vector_db_path / subdir),
    }
    logger.info("Index build complete", extra=stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", default=settings.chunk_strategy, choices=["fixed", "sentence", "semantic"])
    parser.add_argument("--language", default=settings.dataset_language)
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    stats = build(args.strategy, args.language, args.split, args.max_rows)
    print(stats)


if __name__ == "__main__":
    main()

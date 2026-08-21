"""Deterministic demo mode (section 26): runs a fixed set of real dataset
questions through the actual pipeline -- no hardcoded answers. Shows, for
each: transcript (the query as typed/spoken), retrieved contexts, generated
answer, grounding status, and per-stage latency.

Demo questions are sampled straight from the indexed corpus (data/raw/train_hi.jsonl)
so they are guaranteed to be genuinely answerable from the dataset, exercising
the full retrieval->generation->grounding path rather than only guardrail paths.

Usage:
    python scripts/demo.py --num-questions 5
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.embeddings.provider import get_embedding_provider  # noqa: E402
from app.generation.generator import AnswerGenerator  # noqa: E402
from app.ingestion.normalize import load_normalized_documents  # noqa: E402
from app.orchestration.pipeline import RAGPipeline  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402
from app.retrieval.reranker import get_reranker  # noqa: E402

configure_logging()


def _print_divider():
    print("-" * 78)


async def run_demo(num_questions: int, strategy: str) -> None:
    embedder = get_embedding_provider()
    retriever = HybridRetriever(embedder=embedder)
    retriever.load(strategy)
    reranker = get_reranker() if settings.enable_reranker else None
    generator = AnswerGenerator()
    pipeline = RAGPipeline(retriever=retriever, generator=generator, stt_provider=None, reranker=reranker)

    docs = list(load_normalized_documents(split="train", max_rows=num_questions * 5))
    docs = [d for d in docs if any(p.is_selected for p in d.passages)][:num_questions]

    print(f"\nVoice RAG demo -- {len(docs)} real questions from MSMARCO-XI (hi), "
          f"strategy={strategy}\n")

    for i, doc in enumerate(docs, start=1):
        _print_divider()
        print(f"[{i}] User speaks: {doc.query}")

        response = await pipeline.run_text(doc.query)

        print(f"    Transcript:  {response.transcript or doc.query}")
        print(f"    Contexts:    {len(response.contexts)} retrieved "
              f"(top: {response.contexts[0].chunk_id if response.contexts else 'none'})")
        print(f"    Answer:      {response.answer}")
        print(f"    Grounded:    {response.grounded}  (confidence={response.confidence:.2f})")
        if response.guardrail_triggered:
            print(f"    Guardrail:   {response.guardrail_triggered}")
        print(f"    Latency:     total={response.latency_ms.total_ms:.1f}ms "
              f"(retrieval={response.latency_ms.retrieval_ms:.1f}ms, "
              f"generation={response.latency_ms.generation_ms:.1f}ms)")
        print(f"    Reference answer (dataset): {doc.answers[0] if doc.answers else '(none)'}")

    _print_divider()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-questions", type=int, default=5)
    parser.add_argument("--strategy", default=settings.chunk_strategy)
    args = parser.parse_args()
    asyncio.run(run_demo(args.num_questions, args.strategy))


if __name__ == "__main__":
    main()

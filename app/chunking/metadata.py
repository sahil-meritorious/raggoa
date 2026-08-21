"""Strategy D: metadata-aware chunking, plus the chunker registry.

The brief's Strategy D is not an independent text-splitting algorithm --
it's the requirement that every chunk, regardless of how its text was split,
carries its full provenance (doc_id, source query, source passage, strategy
name, index, language). `Chunk` (app/schemas/models.py) already enforces this
for every strategy. `MetadataAwareChunker` wraps any base strategy and adds
one additional signal that the other strategies don't compute on their own:
whether a chunk's source passage was the dataset's own gold-relevant passage
(`is_selected`) and, for multi-chunk passages, whether the *answer text*
overlaps the chunk -- both used by `evaluate_retrieval.py` for context
precision and by guardrails as a light answerability signal.
"""

from __future__ import annotations

from app.chunking.base import BaseChunker
from app.chunking.fixed import FixedWindowChunker
from app.chunking.semantic import SemanticChunker
from app.chunking.sentence import SentenceWindowChunker
from app.schemas.models import Chunk, NormalizedDocument, Passage


def _answer_overlaps(chunk_text: str, answers: list[str], min_shared_tokens: int = 4) -> bool:
    chunk_tokens = set(chunk_text.split())
    for answer in answers:
        shared = chunk_tokens.intersection(answer.split())
        if len(shared) >= min_shared_tokens:
            return True
    return False


class MetadataAwareChunker(BaseChunker):
    """Wraps another chunker; tags each resulting chunk with answer-overlap metadata."""

    def __init__(self, inner: BaseChunker):
        self.inner = inner
        self.strategy_name = inner.strategy_name

    def chunk_passage(self, doc: NormalizedDocument, passage: Passage) -> list[Chunk]:
        chunks = self.inner.chunk_passage(doc, passage)
        for chunk in chunks:
            chunk.answer_overlap = _answer_overlaps(chunk.text, doc.answers)
        return chunks


CHUNKER_REGISTRY: dict[str, type[BaseChunker]] = {
    "fixed": FixedWindowChunker,
    "sentence": SentenceWindowChunker,
    "semantic": SemanticChunker,
}


def build_chunker(strategy: str, **kwargs) -> BaseChunker:
    """Factory used by scripts/build_index.py and scripts/compare_chunking.py."""
    if strategy == "semantic":
        from app.embeddings.provider import get_embedding_provider

        embedder = kwargs.pop("embedder", None) or get_embedding_provider()
        inner: BaseChunker = SemanticChunker(embedder=embedder, **kwargs)
    elif strategy in CHUNKER_REGISTRY:
        inner = CHUNKER_REGISTRY[strategy](**kwargs)
    else:
        raise ValueError(f"Unknown chunk strategy: {strategy!r}. Options: {list(CHUNKER_REGISTRY)}")
    return MetadataAwareChunker(inner)

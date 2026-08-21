"""Shared utilities and the common interface every chunking strategy implements."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from app.schemas.models import Chunk, NormalizedDocument, Passage

# Hindi uses '।' (danda) and '॥' as sentence terminators; English/Hinglish
# text mixed into the same corpus uses '.', '!', '?'. A regex split on any of
# these, kept as delimiters via lookbehind, works across both scripts without
# a heavyweight NLP dependency (nltk's `punkt` has no Hindi model).
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।॥.!?])\s+")


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    return sentences or [text]


def count_tokens(text: str) -> int:
    """Whitespace tokenization -- a reasonable proxy for both Devanagari and
    Latin scripts since neither uses a byte-pair tokenizer here, and it keeps
    chunk-size configuration (`chunk_size_tokens`) intuitive to reason about.
    """
    return len(text.split())


class BaseChunker(ABC):
    """All chunkers turn one document's passages into a flat list of `Chunk`."""

    strategy_name: str = "base"

    @abstractmethod
    def chunk_passage(self, doc: NormalizedDocument, passage: Passage) -> list[Chunk]:
        ...

    def chunk_document(self, doc: NormalizedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for passage in doc.passages:
            chunks.extend(self.chunk_passage(doc, passage))
        return chunks

    def _make_chunk(
        self,
        doc: NormalizedDocument,
        passage: Passage,
        text: str,
        chunk_index: int,
    ) -> Chunk:
        return Chunk(
            chunk_id=f"{passage.passage_id}:{self.strategy_name}:{chunk_index}",
            doc_id=doc.doc_id,
            text=text,
            language=doc.language,
            source_query=doc.query,
            source_passage_id=passage.passage_id,
            chunk_strategy=self.strategy_name,
            chunk_index=chunk_index,
            is_selected_passage=passage.is_selected,
        )

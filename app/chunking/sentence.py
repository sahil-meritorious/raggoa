"""Strategy A: sentence-aware chunking -- combine sentences until a token budget
is reached, with configurable sentence-level overlap between consecutive chunks.
"""

from __future__ import annotations

from app.chunking.base import BaseChunker, count_tokens, split_sentences
from app.core.config import settings
from app.schemas.models import Chunk, NormalizedDocument, Passage


class SentenceWindowChunker(BaseChunker):
    strategy_name = "sentence"

    def __init__(self, window: int | None = None, overlap: int | None = None,
                 max_tokens: int | None = None):
        self.window = window or settings.sentence_window
        self.overlap = overlap if overlap is not None else settings.sentence_overlap
        self.max_tokens = max_tokens or settings.chunk_size_tokens
        if self.overlap >= self.window:
            raise ValueError("sentence_overlap must be smaller than sentence_window")

    def chunk_passage(self, doc: NormalizedDocument, passage: Passage) -> list[Chunk]:
        sentences = split_sentences(passage.text)
        if not sentences:
            return []

        chunks: list[Chunk] = []
        step = self.window - self.overlap
        start = 0
        chunk_index = 0
        while start < len(sentences):
            group = sentences[start : start + self.window]
            # Respect the token budget even within a sentence window, trimming
            # from the end rather than mid-sentence so context stays coherent.
            text_parts: list[str] = []
            running_tokens = 0
            for sent in group:
                n = count_tokens(sent)
                if text_parts and running_tokens + n > self.max_tokens:
                    break
                text_parts.append(sent)
                running_tokens += n
            text = " ".join(text_parts)
            if text:
                chunks.append(self._make_chunk(doc, passage, text, chunk_index))
                chunk_index += 1
            if start + self.window >= len(sentences):
                break
            start += step
        return chunks

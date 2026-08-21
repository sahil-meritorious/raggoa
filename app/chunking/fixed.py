"""Strategy B: fixed/token-window chunking with configurable size and overlap."""

from __future__ import annotations

from app.chunking.base import BaseChunker
from app.core.config import settings
from app.schemas.models import Chunk, NormalizedDocument, Passage


class FixedWindowChunker(BaseChunker):
    strategy_name = "fixed"

    def __init__(self, chunk_size_tokens: int | None = None, overlap_tokens: int | None = None):
        self.chunk_size = chunk_size_tokens or settings.chunk_size_tokens
        self.overlap = overlap_tokens or settings.chunk_overlap_tokens
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap_tokens must be smaller than chunk_size_tokens")

    def chunk_passage(self, doc: NormalizedDocument, passage: Passage) -> list[Chunk]:
        tokens = passage.text.split()
        if not tokens:
            return []

        chunks: list[Chunk] = []
        step = self.chunk_size - self.overlap
        start = 0
        chunk_index = 0
        while start < len(tokens):
            window = tokens[start : start + self.chunk_size]
            text = " ".join(window)
            chunks.append(self._make_chunk(doc, passage, text, chunk_index))
            chunk_index += 1
            if start + self.chunk_size >= len(tokens):
                break
            start += step
        return chunks

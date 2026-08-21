"""Strategy C: semantic chunking -- group consecutive sentences by embedding
similarity rather than a blind character/token count, so a chunk boundary
falls where the topic actually shifts.

The embedding provider is injected rather than imported at module scope: this
keeps the chunker testable without loading a real model and matches the
brief's "dependency injection" quality bar.
"""

from __future__ import annotations

import numpy as np

from app.chunking.base import BaseChunker, count_tokens, split_sentences
from app.core.config import settings
from app.embeddings.provider import EmbeddingProvider
from app.schemas.models import Chunk, NormalizedDocument, Passage


class SemanticChunker(BaseChunker):
    strategy_name = "semantic"

    def __init__(
        self,
        embedder: EmbeddingProvider,
        similarity_threshold: float | None = None,
        max_tokens: int | None = None,
    ):
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold or settings.semantic_similarity_threshold
        self.max_tokens = max_tokens or settings.chunk_size_tokens

    def chunk_passage(self, doc: NormalizedDocument, passage: Passage) -> list[Chunk]:
        sentences = split_sentences(passage.text)
        if not sentences:
            return []
        if len(sentences) == 1:
            return [self._make_chunk(doc, passage, sentences[0], 0)]

        embeddings = self.embedder.embed_documents(sentences)  # (N, dim), already L2-normalized

        groups: list[list[str]] = [[sentences[0]]]
        group_tokens = [count_tokens(sentences[0])]
        for i in range(1, len(sentences)):
            similarity = float(np.dot(embeddings[i], embeddings[i - 1]))
            sent_tokens = count_tokens(sentences[i])
            fits_budget = group_tokens[-1] + sent_tokens <= self.max_tokens
            if similarity >= self.similarity_threshold and fits_budget:
                groups[-1].append(sentences[i])
                group_tokens[-1] += sent_tokens
            else:
                groups.append([sentences[i]])
                group_tokens.append(sent_tokens)

        return [
            self._make_chunk(doc, passage, " ".join(group), idx)
            for idx, group in enumerate(groups)
        ]

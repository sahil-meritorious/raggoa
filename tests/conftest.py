"""Shared pytest fixtures. A deterministic fake embedding provider is used
throughout so tests never need to load a real transformer model or hit the
network -- only test_embeddings.py exercises the real model, and only when
explicitly requested.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from app.embeddings.provider import EmbeddingProvider


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic, hash-based pseudo-embeddings: same text -> same vector,
    normalized to unit length so cosine-similarity code under test behaves
    the same way it would with real embeddings.
    """

    dimension = 16

    def _embed_one(self, text: str) -> np.ndarray:
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        vec = rng.normal(size=self.dimension).astype(np.float32)
        return vec / np.linalg.norm(vec)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._embed_one(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_one(text)


@pytest.fixture
def fake_embedder() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


@pytest.fixture
def sample_raw_record() -> dict:
    return {
        "query_id": 42,
        "query_type": "DESCRIPTION",
        "query": "यह एक परीक्षण प्रश्न है?",
        "Answer": "यह परीक्षण उत्तर है।",
        "Eng_Query": "is this a test question?",
        "Eng_Answer": "this is a test answer.",
        "source_lang": "eng_Latn",
        "target_lang": "hin_Deva",
        "passages": {
            "English_passages": ["First passage.", "Second passage.", "Third passage."],
            "Translated_passages": ["पहला अनुच्छेद है। यह दूसरा वाक्य है।", "दूसरा अनुच्छेद है।", "तीसरा अनुच्छेद है।"],
            "is_selected": [1, 0, 0],
        },
    }

import pytest

from app.retrieval.bm25 import BM25Store, tokenize
from app.retrieval.dense import DenseVectorStore
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.schemas.models import Chunk, RetrievedChunk


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(chunk_id=cid, doc_id="d1", text=text, language="hi", source_query="q",
                 source_passage_id="d1#p0", chunk_strategy="fixed", chunk_index=0)


def test_tokenize_handles_devanagari_and_latin():
    tokens = tokenize("यह Hello, world! परीक्षण")
    assert "यह" in tokens
    assert "hello" in tokens
    assert "world" in tokens


def test_dense_store_build_save_load_roundtrip(tmp_path, fake_embedder):
    chunks = [_chunk("c1", "पहला अनुच्छेद"), _chunk("c2", "दूसरा अनुच्छेद"), _chunk("c3", "unrelated text")]
    store = DenseVectorStore(index_dir=tmp_path)
    store.build(chunks, fake_embedder)
    store.save("test_strategy")

    loaded = DenseVectorStore(index_dir=tmp_path)
    loaded.load("test_strategy")
    results = loaded.search(fake_embedder.embed_query("पहला अनुच्छेद"), top_k=2)
    assert len(results) == 2
    assert results[0].chunk_id == "c1"  # exact match should rank first


def test_dense_store_raises_without_load(tmp_path):
    import numpy as np

    store = DenseVectorStore(index_dir=tmp_path)
    with pytest.raises(RuntimeError):
        store.search(np.zeros(16, dtype="float32"), top_k=1)


def test_bm25_store_build_save_load_roundtrip(tmp_path):
    # A handful of distractor chunks so BM25's IDF for the matched terms is
    # meaningfully positive -- with only 2 total docs, IDF collapses to ~0.
    chunks = [
        _chunk("c1", "मैनहट्टन परियोजना सफलता विज्ञान अनुसंधान"),
        _chunk("c2", "unrelated content here about something else"),
        _chunk("c3", "another distractor passage about cooking recipes"),
        _chunk("c4", "yet another distractor passage about sports"),
        _chunk("c5", "final distractor passage about weather patterns"),
    ]
    store = BM25Store(index_dir=tmp_path)
    store.build(chunks)
    store.save("test_strategy")

    loaded = BM25Store(index_dir=tmp_path)
    loaded.load("test_strategy")
    results = loaded.search("मैनहट्टन परियोजना", top_k=2)
    assert results[0].chunk_id == "c1"


def test_bm25_search_excludes_zero_score_results(tmp_path):
    chunks = [_chunk("c1", "apple banana"), _chunk("c2", "completely different topic")]
    store = BM25Store(index_dir=tmp_path)
    store.build(chunks)
    results = store.search("apple", top_k=5)
    assert all(r.score > 0 for r in results)


def test_reciprocal_rank_fusion_boosts_items_in_both_lists():
    dense = [RetrievedChunk(chunk_id="a", text="", score=0.9, metadata={}),
              RetrievedChunk(chunk_id="b", text="", score=0.8, metadata={})]
    bm25 = [RetrievedChunk(chunk_id="b", text="", score=10.0, metadata={}),
            RetrievedChunk(chunk_id="c", text="", score=8.0, metadata={})]
    fused = reciprocal_rank_fusion([dense, bm25], k=60)
    # "b" appears in both lists -> should outrank "a" and "c" which appear once each
    assert fused[0].chunk_id == "b"
    assert {c.chunk_id for c in fused} == {"a", "b", "c"}


def test_reciprocal_rank_fusion_handles_empty_lists():
    assert reciprocal_rank_fusion([[], []]) == []

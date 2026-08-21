import numpy as np


def test_fake_embedder_is_deterministic(fake_embedder):
    v1 = fake_embedder.embed_query("hello")
    v2 = fake_embedder.embed_query("hello")
    assert np.allclose(v1, v2)


def test_fake_embedder_is_normalized(fake_embedder):
    v = fake_embedder.embed_query("hello")
    assert abs(np.linalg.norm(v) - 1.0) < 1e-5


def test_fake_embedder_batches_documents(fake_embedder):
    out = fake_embedder.embed_documents(["a", "b", "c"])
    assert out.shape == (3, fake_embedder.dimension)


def test_different_texts_yield_different_vectors(fake_embedder):
    v1 = fake_embedder.embed_query("apple")
    v2 = fake_embedder.embed_query("banana")
    assert not np.allclose(v1, v2)

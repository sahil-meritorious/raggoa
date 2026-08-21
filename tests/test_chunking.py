from app.chunking.fixed import FixedWindowChunker
from app.chunking.metadata import MetadataAwareChunker, build_chunker
from app.chunking.semantic import SemanticChunker
from app.chunking.sentence import SentenceWindowChunker
from app.ingestion.normalize import normalize_record


def _doc(sample_raw_record):
    return normalize_record(sample_raw_record, language="hi", split="train")


def test_fixed_window_chunker_respects_size_and_overlap():
    chunker = FixedWindowChunker(chunk_size_tokens=5, overlap_tokens=2)
    text = " ".join(f"w{i}" for i in range(12))
    from app.schemas.models import NormalizedDocument, Passage

    doc = NormalizedDocument(doc_id="d1", query="q", passages=[], language="hi")
    passage = Passage(passage_id="d1#p0", text=text, rank=0)

    chunks = chunker.chunk_passage(doc, passage)
    assert len(chunks[0].text.split()) == 5
    # step = size - overlap = 3, so chunk 1 starts at token index 3
    assert chunks[1].text.split()[0] == "w3"
    assert all(c.chunk_strategy == "fixed" for c in chunks)


def test_fixed_window_chunker_rejects_invalid_overlap():
    import pytest
    with pytest.raises(ValueError):
        FixedWindowChunker(chunk_size_tokens=10, overlap_tokens=10)


def test_sentence_chunker_groups_sentences(sample_raw_record):
    doc = _doc(sample_raw_record)
    chunker = SentenceWindowChunker(window=2, overlap=0, max_tokens=1000)
    chunks = chunker.chunk_document(doc)
    assert len(chunks) > 0
    assert all(c.doc_id == doc.doc_id for c in chunks)
    assert all(c.chunk_strategy == "sentence" for c in chunks)


def test_semantic_chunker_uses_similarity(fake_embedder, sample_raw_record):
    doc = _doc(sample_raw_record)
    chunker = SemanticChunker(embedder=fake_embedder, similarity_threshold=-1.0)  # always merge
    chunks = chunker.chunk_document(doc)
    # threshold -1.0 means every sentence merges into one chunk per passage
    assert len(chunks) == len(doc.passages)


def test_semantic_chunker_splits_on_low_similarity(fake_embedder, sample_raw_record):
    doc = _doc(sample_raw_record)
    chunker = SemanticChunker(embedder=fake_embedder, similarity_threshold=2.0)  # never merge
    chunks = chunker.chunk_document(doc)
    total_sentences = sum(
        len(__import__("app.chunking.base", fromlist=["split_sentences"]).split_sentences(p.text))
        for p in doc.passages
    )
    assert len(chunks) == total_sentences


def test_metadata_aware_chunker_flags_answer_overlap():
    from app.schemas.models import NormalizedDocument, Passage

    answer = "मैनहट्टन परियोजना की सफलता का तत्काल प्रभाव लाखों जीवन पर पड़ा"
    doc = NormalizedDocument(
        doc_id="d1", query="q", answers=[answer], language="hi",
        passages=[Passage(passage_id="d1#p0", text=answer, is_selected=True, rank=0)],
    )
    chunker = build_chunker("sentence")
    assert isinstance(chunker, MetadataAwareChunker)
    chunks = chunker.chunk_document(doc)
    assert any(c.answer_overlap for c in chunks if c.is_selected_passage)


def test_metadata_aware_chunker_does_not_flag_unrelated_text():
    from app.schemas.models import NormalizedDocument, Passage

    doc = NormalizedDocument(
        doc_id="d1", query="q", answers=["completely unrelated answer text here"], language="hi",
        passages=[Passage(passage_id="d1#p0", text="कोई मेल नहीं खाता अनुच्छेद", is_selected=True, rank=0)],
    )
    chunker = build_chunker("sentence")
    chunks = chunker.chunk_document(doc)
    assert not any(c.answer_overlap for c in chunks)


def test_build_chunker_rejects_unknown_strategy():
    import pytest
    with pytest.raises(ValueError):
        build_chunker("nonexistent")


def test_chunk_ids_are_deterministic_and_unique(sample_raw_record):
    doc = _doc(sample_raw_record)
    chunker = FixedWindowChunker(chunk_size_tokens=5, overlap_tokens=1)
    chunks_a = chunker.chunk_document(doc)
    chunks_b = chunker.chunk_document(doc)
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert len({c.chunk_id for c in chunks_a}) == len(chunks_a)

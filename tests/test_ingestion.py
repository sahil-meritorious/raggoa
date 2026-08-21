import json

import pytest

from app.ingestion.dataset import DatasetNotDownloadedError, load_raw_records
from app.ingestion.normalize import normalize_record


def test_load_raw_records_missing_file_raises(tmp_path, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    with pytest.raises(DatasetNotDownloadedError):
        list(load_raw_records(language="hi", split="train"))


def test_load_raw_records_reads_jsonl(tmp_path, monkeypatch, sample_raw_record):
    from app.core.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "train_hi.jsonl").write_text(json.dumps(sample_raw_record) + "\n", encoding="utf-8")

    records = list(load_raw_records(language="hi", split="train"))
    assert len(records) == 1
    assert records[0]["query_id"] == 42


def test_load_raw_records_respects_max_rows(tmp_path, monkeypatch, sample_raw_record):
    from app.core.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    lines = "\n".join(json.dumps({**sample_raw_record, "query_id": i}) for i in range(5))
    (raw_dir / "train_hi.jsonl").write_text(lines + "\n", encoding="utf-8")

    records = list(load_raw_records(language="hi", split="train", max_rows=2))
    assert len(records) == 2


def test_normalize_record_builds_deterministic_ids(sample_raw_record):
    doc = normalize_record(sample_raw_record, language="hi", split="train")

    assert doc.doc_id == "msmarco-xi:hi:train:42"
    assert doc.query == "यह एक परीक्षण प्रश्न है?"
    assert doc.answers == ["यह परीक्षण उत्तर है।"]
    assert len(doc.passages) == 3
    assert doc.passages[0].is_selected is True
    assert doc.passages[1].is_selected is False
    assert doc.passages[0].passage_id == f"{doc.doc_id}#p0"
    assert doc.metadata["num_selected_passages"] == 1


def test_normalize_record_is_deterministic_across_calls(sample_raw_record):
    doc1 = normalize_record(sample_raw_record, language="hi", split="train")
    doc2 = normalize_record(sample_raw_record, language="hi", split="train")
    assert doc1.doc_id == doc2.doc_id
    assert [p.passage_id for p in doc1.passages] == [p.passage_id for p in doc2.passages]


def test_normalize_record_skips_empty_passages():
    raw = {
        "query_id": 1, "query": "q", "Answer": "a", "Eng_Query": "q", "Eng_Answer": "a",
        "source_lang": "en", "target_lang": "hi",
        "passages": {"English_passages": ["x", ""], "Translated_passages": ["पाठ", "  "], "is_selected": [1, 0]},
    }
    doc = normalize_record(raw, language="hi", split="train")
    assert len(doc.passages) == 1

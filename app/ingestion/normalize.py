"""Normalize raw MSMARCO-XI records into the internal `NormalizedDocument` representation.

Each raw record is one query with up to 10 candidate passages (see
`Passage.is_selected`, taken directly from the dataset's own relevance
judgment) rather than a single flat string -- we deliberately keep passages
as discrete units here so chunking strategies downstream can reason about
passage boundaries instead of re-splitting a blind concatenation.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator

from app.ingestion.dataset import load_raw_records
from app.schemas.models import NormalizedDocument, Passage


def make_doc_id(language: str, split: str, query_id: int | str) -> str:
    """Deterministic, reproducible document id."""
    return f"msmarco-xi:{language}:{split}:{query_id}"


def make_passage_id(doc_id: str, index: int) -> str:
    return f"{doc_id}#p{index}"


def _content_fingerprint(text: str) -> str:
    """Short stable hash for deduplication / cache-keying, not used as an id."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def normalize_record(raw: dict, language: str, split: str) -> NormalizedDocument:
    doc_id = make_doc_id(language, split, raw["query_id"])

    raw_passages = raw.get("passages") or {}
    translated = raw_passages.get("Translated_passages") or []
    english = raw_passages.get("English_passages") or []
    is_selected_flags = raw_passages.get("is_selected") or []

    passages: list[Passage] = []
    for idx, text in enumerate(translated):
        if not text or not text.strip():
            continue
        passages.append(
            Passage(
                passage_id=make_passage_id(doc_id, idx),
                text=text.strip(),
                text_en=english[idx].strip() if idx < len(english) and english[idx] else None,
                is_selected=bool(is_selected_flags[idx]) if idx < len(is_selected_flags) else False,
                rank=idx,
            )
        )

    answer = (raw.get("Answer") or "").strip()

    return NormalizedDocument(
        doc_id=doc_id,
        query=(raw.get("query") or "").strip(),
        query_en=(raw.get("Eng_Query") or "").strip() or None,
        answers=[answer] if answer else [],
        passages=passages,
        language=language,
        metadata={
            "query_id": raw.get("query_id"),
            "query_type": raw.get("query_type"),
            "source_lang": raw.get("source_lang"),
            "target_lang": raw.get("target_lang"),
            "eng_answer": raw.get("Eng_Answer"),
            "split": split,
            "num_passages": len(passages),
            "num_selected_passages": sum(1 for p in passages if p.is_selected),
            "fingerprint": _content_fingerprint(raw.get("query", "")),
        },
    )


def load_normalized_documents(
    language: str | None = None,
    split: str = "train",
    max_rows: int | None = None,
) -> Iterator[NormalizedDocument]:
    from app.core.config import settings

    language = language or settings.dataset_language
    for raw in load_raw_records(language=language, split=split, max_rows=max_rows):
        doc = normalize_record(raw, language=language, split=split)
        if not doc.query or not doc.passages:
            continue  # skip malformed/empty rows -- nothing to retrieve or evaluate against
        yield doc

"""Load raw MSMARCO-XI records from the local JSONL subset produced by
`scripts/download_dataset.py`.

See that script's module docstring for why we read local JSONL rather than
calling `datasets.load_dataset("ai4bharat/MSMARCO-XI", "hi", split="train")`
directly at runtime: the upstream loader script is broken, and the raw
Parquet is a single ~9.7GB row group unsuited to repeated on-demand reads.
This module is intentionally decoupled from that download step so a future
fix upstream (or a switch to a different language config) only requires
re-running the download script -- no code changes here.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from app.core.config import settings


class DatasetNotDownloadedError(RuntimeError):
    pass


def _raw_path(language: str, split: str) -> Path:
    return settings.data_dir / "raw" / f"{split}_{language}.jsonl"


def load_raw_records(
    language: str | None = None,
    split: str = "train",
    max_rows: int | None = None,
) -> Iterator[dict]:
    """Yield raw MSMARCO-XI records (original schema, untouched) one at a time."""
    language = language or settings.dataset_language
    path = _raw_path(language, split)
    if not path.exists():
        raise DatasetNotDownloadedError(
            f"No local dataset file at {path}. Run: "
            f"python scripts/download_dataset.py --language {language}"
        )
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_rows is not None and i >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def count_raw_records(language: str | None = None, split: str = "train") -> int:
    language = language or settings.dataset_language
    path = _raw_path(language, split)
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())

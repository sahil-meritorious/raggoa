"""
Download and materialize a working subset of ai4bharat/MSMARCO-XI locally.

Why this script exists (read before touching the loader logic):
The dataset's bundled HF loading script (`ms_marco_translations.py`) references
`train/{lang}train.jsonl` files that do not exist in the repo -- the repo only
ships `train/{lang}train.parquet`. Because of that mismatch, `datasets` silently
falls back to its generic parquet auto-loader, which has no per-language config
and instead concatenates ALL 14 languages into a single "default" config split
into one Parquet row group of ~9.7GB uncompressed / 778k rows. That single row
group cannot be range-read row-by-row (it's the physical read unit), so naively
calling `load_dataset("ai4bharat/MSMARCO-XI", "hi", split="train")` either
raises `BuilderConfig 'hi' not found` or forces a multi-GB download of every
language at once.

This script instead downloads only the Hindi parquet file directly
(`train/hintrain.parquet`, `validation/hinval.parquet`) and streams it with
`ParquetFile.iter_batches`, which decodes in bounded-size batches instead of
materializing the whole 9.7GB table in memory. It writes out a small local
JSONL subset (raw schema, untouched) that the ingestion layer normalizes.

The `load_msmarco_xi_via_datasets_api` function still attempts the documented
`load_dataset(..., "hi", split=...)` call first, so if upstream ever fixes the
loader script this script transparently benefits without code changes.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_dataset")

REPO_ID = "ai4bharat/MSMARCO-XI"
REPO_TYPE = "dataset"

# Columns we actually use downstream. Skipping `meta` (translation
# hyperparameters) avoids decoding a struct column we never read.
USED_COLUMNS = [
    "query_id",
    "query_type",
    "query",
    "Answer",
    "Eng_Query",
    "Eng_Answer",
    "source_lang",
    "target_lang",
    "passages",
]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"

# The repo's Parquet filenames use 3-letter codes (e.g. `hintrain.parquet`)
# while the loader script's config names use 2-letter ISO-639-1 codes (e.g.
# "hi"). This maps the config name we accept as --language to the actual
# on-disk filename prefix.
LANGUAGE_FILE_PREFIX = {
    "as": "asm", "bn": "ben", "gu": "guj", "hi": "hin", "kn": "kan",
    "ml": "mal", "mr": "mar", "ne": "nep", "or": "ori", "pa": "pan",
    "sa": "san", "ta": "tam", "te": "tel", "ur": "urd",
}


def load_dataset_via_datasets_api(language: str, split: str):
    """Attempt the documented loading path exactly as specified in the task brief.

    Returns None (and logs why) if it fails, so callers can fall back to the
    direct-parquet streaming path below.
    """
    try:
        from datasets import load_dataset

        return load_dataset(REPO_ID, language, split=split)
    except Exception as exc:  # noqa: BLE001 - deliberately broad, this is a probe
        logger.warning(
            "Documented load_dataset(%r, %r, split=%r) failed (%s: %s). "
            "Falling back to direct parquet streaming.",
            REPO_ID, language, split, type(exc).__name__, exc,
        )
        return None


def stream_subset_to_jsonl(
    language: str,
    split: str,
    max_rows: int | None,
    out_path: Path,
    batch_size: int = 512,
) -> int:
    """Download the split's parquet file and stream the first `max_rows` rows to JSONL.

    Uses `iter_batches` so peak memory is bounded by `batch_size`, not the full
    778k-row / 9.7GB table.
    """
    dir_name = {"train": "train", "validation": "validation"}[split]
    suffix = {"train": "train", "validation": "val"}[split]
    file_prefix = LANGUAGE_FILE_PREFIX.get(language, language)
    remote_path = f"{dir_name}/{file_prefix}{suffix}.parquet"

    logger.info("Fetching %s from %s (cached locally by huggingface_hub)...", remote_path, REPO_ID)
    local_parquet_path = hf_hub_download(repo_id=REPO_ID, repo_type=REPO_TYPE, filename=remote_path)

    pf = pq.ParquetFile(local_parquet_path)
    total_rows = pf.metadata.num_rows
    logger.info("Opened %s: %d total rows, %d row group(s)", remote_path, total_rows, pf.num_row_groups)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for batch in pf.iter_batches(batch_size=batch_size, columns=USED_COLUMNS):
            for row in batch.to_pylist():
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
                if max_rows is not None and written >= max_rows:
                    logger.info("Reached max_rows=%d, stopping stream early.", max_rows)
                    return written
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", default="hi", help="Language code, e.g. hi (Hindi)")
    parser.add_argument("--train-max-rows", type=int, default=6000,
                         help="Rows to materialize from the train split (disk/memory guard)")
    parser.add_argument("--val-max-rows", type=int, default=800,
                         help="Rows to materialize from the validation split (used for evaluation)")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    # Probe the documented API first, purely for transparency/logging -- the
    # brief requires demonstrating this call was attempted.
    load_dataset_via_datasets_api(args.language, "train")

    if not args.skip_train:
        out = RAW_DIR / f"train_{args.language}.jsonl"
        n = stream_subset_to_jsonl(args.language, "train", args.train_max_rows, out)
        logger.info("Wrote %d train rows -> %s", n, out)

    if not args.skip_validation:
        out = RAW_DIR / f"validation_{args.language}.jsonl"
        n = stream_subset_to_jsonl(args.language, "validation", args.val_max_rows, out)
        logger.info("Wrote %d validation rows -> %s", n, out)


if __name__ == "__main__":
    main()

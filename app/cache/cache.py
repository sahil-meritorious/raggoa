"""Hash-keyed disk cache shared by retrieval and generation stages.

Keys are SHA-256 hashes of the inputs that determine the output (query text,
top_k, chunk ids) rather than the raw text itself, so cache entries don't
double as a second copy of potentially sensitive user input sitting on disk.
Caching is a pure latency optimization (section 18/15) and is fully
bypassable via `ENABLE_CACHE=false`.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Any

from diskcache import Cache

from app.core.config import settings


def hash_key(*parts: Any) -> str:
    payload = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def get_cache() -> Cache | None:
    if not settings.enable_cache:
        return None
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    return Cache(str(settings.cache_dir))


def cache_get(key: str) -> Any | None:
    cache = get_cache()
    if cache is None:
        return None
    return cache.get(key)


def cache_set(key: str, value: Any, expire: float | None = None) -> None:
    cache = get_cache()
    if cache is None:
        return
    cache.set(key, value, expire=expire)

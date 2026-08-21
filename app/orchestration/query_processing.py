"""Lightweight query normalization (section 10).

Deliberately conservative: whitespace/Unicode/punctuation cleanup only. No
paraphrasing, spell-correction or query rewriting -- the brief is explicit
that meaning must not change, and Hindi/English/Hinglish tokens are all
preserved as-is rather than translated or transliterated.
"""

from __future__ import annotations

import re
import unicodedata

_MULTI_WHITESPACE_RE = re.compile(r"\s+")
# Trailing/leading punctuation that STT transcripts sometimes carry (stray
# quotes, repeated question marks) -- trimmed, not stripped from mid-text.
_EDGE_PUNCT_RE = re.compile(r'^[\s"\'.,!?।]+|[\s"\'.,!?।]+$')


def normalize_query(text: str) -> str:
    if not text:
        return ""
    # NFC keeps Devanagari combining marks in their canonical composed form,
    # which matters for consistent tokenization/embedding downstream.
    text = unicodedata.normalize("NFC", text)
    text = _MULTI_WHITESPACE_RE.sub(" ", text).strip()
    text = _EDGE_PUNCT_RE.sub("", text)
    return text.strip()

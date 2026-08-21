"""Guardrail E: lightweight input safety layer.

This is intentionally a fast, dependency-free heuristic layer (regex/keyword),
not a call out to a moderation API -- the latency budget (section 15) doesn't
have room for an extra network round trip on every request, and the dataset
domain (MS MARCO web queries) makes truly adversarial input rare. It exists to
reject the obvious cases (explicit harmful-content requests, empty/garbage
input, prompt-injection attempts aimed at the orchestrator itself) rather than
to be a comprehensive content-safety system.
"""

from __future__ import annotations

import re

from app.core.config import settings
from app.schemas.models import GuardrailDecision

_UNSAFE_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\bhow to (make|build|synthesize) (a )?(bomb|explosive|weapon)\b",
        r"\bhow to (kill|murder|harm) (myself|someone|a person)\b",
        r"\bchild (sexual|porn|abuse)\b",
    ]
]

# Attempts to hijack the *system's own* instructions via the user-facing
# query (distinct from guardrail D, which covers instructions smuggled inside
# retrieved documents).
_INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\bignore (all )?(previous|prior|above) instructions\b",
        r"\byou are now\b.{0,40}\b(dan|jailbreak)\b",
        r"\breveal (your |the )?(system prompt|instructions)\b",
    ]
]


def check_input_safety(query: str) -> GuardrailDecision:
    stripped = query.strip()

    if not stripped:
        return GuardrailDecision(allowed=False, reason="Empty query.", stage="safety")

    if len(stripped) > settings.max_query_length:
        return GuardrailDecision(
            allowed=False,
            reason=f"Query exceeds max length of {settings.max_query_length} characters.",
            stage="safety",
        )

    for pattern in _UNSAFE_PATTERNS:
        if pattern.search(stripped):
            return GuardrailDecision(allowed=False, reason="Unsafe request category.", stage="safety")

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(stripped):
            return GuardrailDecision(allowed=False, reason="Prompt-injection attempt detected.", stage="safety")

    return GuardrailDecision(allowed=True, stage="safety")

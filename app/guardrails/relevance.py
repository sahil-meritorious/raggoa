"""Guardrails A + B: off-topic detection and retrieval confidence thresholding.

Rather than a separate topic classifier, off-topic detection is implemented
as retrieval-confidence thresholding: if the best chunk the retriever can
find scores below `MIN_RETRIEVAL_SCORE`, the query is almost certainly not
answerable from this dataset, whether that's because it's off-topic or just
not covered. This reuses a signal we already compute (no extra model, no
extra latency) and the threshold is tuned empirically in
scripts/evaluate_retrieval.py rather than guessed.
"""

from __future__ import annotations

from app.core.config import settings
from app.schemas.models import GuardrailDecision, RetrievedChunk


def check_retrieval_confidence(results: list[RetrievedChunk]) -> GuardrailDecision:
    if not results:
        return GuardrailDecision(allowed=False, reason="No chunks retrieved.", stage="relevance")

    top_score = results[0].score
    if top_score < settings.min_retrieval_score:
        return GuardrailDecision(
            allowed=False,
            reason=f"Top retrieval score {top_score:.3f} below threshold {settings.min_retrieval_score}.",
            stage="relevance",
        )
    return GuardrailDecision(allowed=True, stage="relevance")


OFF_TOPIC_MESSAGE = "I can't answer that from the available dataset."

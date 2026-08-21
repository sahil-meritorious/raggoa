"""Guardrail C: post-generation grounding validation.

Defense in depth: the LLM already self-reports `grounded` (prompt rule 9,
9 in section 12), but a model can misjudge or fabricate that flag. This
module independently verifies lexical overlap between the generated answer
and the actual retrieved context text, and downgrades `grounded` to False
if the model's self-report isn't backed by real overlap -- the model's claim
is never trusted on its own.
"""

from __future__ import annotations

from app.core.config import settings
from app.retrieval.bm25 import tokenize
from app.schemas.models import GeneratedAnswer, GuardrailDecision, RetrievedChunk


def _lexical_overlap_ratio(answer: str, contexts: list[RetrievedChunk]) -> float:
    answer_tokens = set(tokenize(answer))
    if not answer_tokens:
        return 0.0
    context_tokens: set[str] = set()
    for c in contexts:
        context_tokens.update(tokenize(c.text))
    shared = answer_tokens & context_tokens
    return len(shared) / len(answer_tokens)


def verify_grounding(
    generated: GeneratedAnswer,
    contexts: list[RetrievedChunk],
) -> tuple[GeneratedAnswer, GuardrailDecision]:
    if not generated.grounded or not contexts:
        return generated, GuardrailDecision(allowed=True, stage="grounding")

    overlap = _lexical_overlap_ratio(generated.answer, contexts)
    if overlap < settings.grounding_threshold:
        downgraded = generated.model_copy(update={
            "grounded": False,
            "confidence": min(generated.confidence, 0.3),
        })
        return downgraded, GuardrailDecision(
            allowed=True,
            reason=f"Lexical overlap {overlap:.2f} below grounding threshold "
                   f"{settings.grounding_threshold}; downgraded to ungrounded.",
            stage="grounding",
        )
    return generated, GuardrailDecision(allowed=True, stage="grounding")


UNGROUNDED_MESSAGE = "The available context does not provide enough information to answer reliably."

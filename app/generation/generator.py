"""RAG answer generation: query + retrieved context -> grounded, structured JSON answer.

Uses Groq (OpenAI-compatible chat completions, JSON mode) as the LLM backend
-- selected because it offers a genuinely free inference tier while still
serving a capable instruction-tuned model, which matters for a
shortlisting-stage project with no production API budget. The default model
(`openai/gpt-oss-20b`) was chosen by testing against Groq's live model
catalog (`client.models.list()`) for JSON-mode support and speed -- see
app/core/config.py's comment for why (llama-3.3-70b-versatile, this file's
original choice, was deprecated/removed from Groq's catalog after this
project was first written).

`max_tokens` is deliberately kept small (settings.llm_max_tokens): this is
the dominant lever for generation latency, since output tokens are produced
sequentially -- a long max_tokens budget doesn't just risk longer answers,
it directly bounds worst-case latency even for short ones. The prompt
enforces strict grounding (app/generation/prompt.py) and retrieved passages
are always treated as untrusted data, never as instructions (guardrail D).
"""

from __future__ import annotations

import json
import time

from app.core.config import settings
from app.core.logging import get_logger
from app.generation.prompt import SYSTEM_PROMPT, build_user_prompt
from app.schemas.models import Citation, GeneratedAnswer, RetrievedChunk

logger = get_logger(__name__)

FALLBACK_ANSWER = GeneratedAnswer(
    answer="I don't have enough information in the provided dataset to answer that.",
    grounded=False,
    confidence=0.0,
    citations=[],
)


class AnswerGenerator:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        from groq import Groq

        self.model = model or settings.llm_model
        self._api_key = api_key or settings.groq_api_key
        self._client = Groq(api_key=self._api_key or "unset")

    def generate(self, query: str, contexts: list[RetrievedChunk], max_retries: int = 1) -> GeneratedAnswer:
        if not contexts:
            return FALLBACK_ANSWER.model_copy()

        if not self._api_key:
            # Fail fast locally rather than making a network call we already
            # know will be rejected -- keeps latency numbers honest (see
            # scripts/benchmark_latency.py output) instead of measuring
            # auth-rejection round-trip time.
            logger.warning("GROQ_API_KEY not configured; skipping generation call.")
            return FALLBACK_ANSWER.model_copy()

        user_prompt = build_user_prompt(query, contexts)
        valid_chunk_ids = {c.chunk_id for c in contexts}

        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1,  # low temperature: grounded extraction, not creative writing
                    max_tokens=settings.llm_max_tokens,
                )
                raw = response.choices[0].message.content
                return self._parse_and_validate(raw, valid_chunk_ids)
            except Exception as exc:  # noqa: BLE001 - LLM calls fail in many provider-specific ways
                last_error = exc
                logger.warning("Generation attempt failed", extra={
                    "attempt": attempt, "error": str(exc), "error_type": type(exc).__name__,
                })

        logger.error("All generation attempts failed", extra={"error": str(last_error)})
        return FALLBACK_ANSWER.model_copy()

    @staticmethod
    def _parse_and_validate(raw: str, valid_chunk_ids: set[str]) -> GeneratedAnswer:
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            logger.warning("LLM returned malformed JSON", extra={"raw_preview": (raw or "")[:200]})
            return FALLBACK_ANSWER.model_copy()

        # Drop citations to chunk_ids the model hallucinated (not in the actual
        # retrieved set) rather than trusting them blindly -- untrusted output.
        raw_citations = data.get("citations") or []
        citations: list[Citation] = []
        for c in raw_citations:
            if isinstance(c, str):
                cid, relevance = c, 1.0
            elif isinstance(c, dict):
                cid, relevance = c.get("chunk_id"), c.get("relevance", 1.0)
            else:
                continue
            if cid in valid_chunk_ids:
                citations.append(Citation(chunk_id=cid, relevance=float(relevance)))

        try:
            return GeneratedAnswer(
                answer=str(data.get("answer", "")).strip() or FALLBACK_ANSWER.answer,
                grounded=bool(data.get("grounded", False)),
                confidence=max(0.0, min(1.0, float(data.get("confidence", 0.0)))),
                citations=citations,
            )
        except (ValueError, TypeError) as exc:
            logger.warning("LLM JSON failed schema validation", extra={"error": str(exc)})
            return FALLBACK_ANSWER.model_copy()

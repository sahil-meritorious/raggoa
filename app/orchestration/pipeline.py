"""The orchestration/harness layer (section 13): typed stages with logging,
timing and guardrails, wired together into one request lifecycle. This is
the only place that calls STT, retrieval, reranking and generation in
sequence -- the API layer just calls `RAGPipeline.run_audio` / `run_text`.

Stage order:
    input validation -> [audio validation -> STT] -> query normalization ->
    safety guardrail -> hybrid retrieval -> relevance guardrail ->
    reranking (optional) -> generation -> grounding guardrail -> response
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager

from app.cache.cache import cache_get, cache_set, hash_key
from app.core.config import settings
from app.core.logging import get_logger, set_request_id
from app.generation.generator import AnswerGenerator
from app.guardrails.grounding import UNGROUNDED_MESSAGE, verify_grounding
from app.guardrails.relevance import OFF_TOPIC_MESSAGE, check_retrieval_confidence
from app.guardrails.safety import check_input_safety
from app.orchestration.query_processing import normalize_query
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.schemas.models import (
    LatencyBreakdown,
    QueryResponse,
    RetrievalMode,
    RetrievedChunk,
    RetrievedContextOut,
)
from app.stt.base import SpeechToTextProvider, TranscriptionError

logger = get_logger(__name__)


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        generator: AnswerGenerator,
        stt_provider: SpeechToTextProvider | None = None,
        reranker: CrossEncoderReranker | None = None,
    ):
        self.retriever = retriever
        self.generator = generator
        self.stt_provider = stt_provider
        self.reranker = reranker

    # -- public entry points -----------------------------------------------

    async def run_audio(self, audio: bytes, filename: str = "audio.wav", top_k: int | None = None) -> QueryResponse:
        request_id = str(uuid.uuid4())
        set_request_id(request_id)
        latency = LatencyBreakdown()
        t_total = time.perf_counter()

        if self.stt_provider is None:
            return self._error_response(request_id, latency, "STT provider not configured.")

        with self._timed(latency, "stt_ms"):
            try:
                transcription = await self.stt_provider.transcribe(audio, filename)
            except TranscriptionError as exc:
                logger.error("STT failed", extra={"error": str(exc)})
                return self._error_response(request_id, latency, f"Speech-to-text failed: {exc}")

        if transcription.is_empty:
            logger.info("Empty transcription", extra={"request_id": request_id})
            return self._error_response(request_id, latency, "Could not detect any speech in the audio.",
                                         transcript="")

        response = await self._run_pipeline_from_text(
            request_id, latency, t_total, transcription.text, top_k,
        )
        response.transcript = transcription.text
        return response

    async def run_text(self, query: str, top_k: int | None = None) -> QueryResponse:
        request_id = str(uuid.uuid4())
        set_request_id(request_id)
        latency = LatencyBreakdown()
        t_total = time.perf_counter()
        return await self._run_pipeline_from_text(request_id, latency, t_total, query, top_k)

    # -- shared pipeline body -----------------------------------------------

    async def _run_pipeline_from_text(
        self, request_id: str, latency: LatencyBreakdown, t_total: float,
        raw_query: str, top_k: int | None,
    ) -> QueryResponse:
        with self._timed(latency, "query_processing_ms"):
            query = normalize_query(raw_query)

        safety_decision = check_input_safety(query)
        if not safety_decision.allowed:
            logger.info("Blocked by safety guardrail", extra={"reason": safety_decision.reason})
            latency.total_ms = (time.perf_counter() - t_total) * 1000
            return QueryResponse(
                request_id=request_id, answer=safety_decision.reason or "Request rejected.",
                grounded=False, confidence=0.0, latency_ms=latency,
                guardrail_triggered="safety",
            )

        top_k = top_k or settings.top_k

        with self._timed(latency, "retrieval_ms"):
            contexts = self._retrieve_cached(query, top_k)

        relevance_decision = check_retrieval_confidence(contexts)
        if not relevance_decision.allowed:
            logger.info("Blocked by relevance guardrail", extra={"reason": relevance_decision.reason})
            latency.total_ms = (time.perf_counter() - t_total) * 1000
            return QueryResponse(
                request_id=request_id, answer=OFF_TOPIC_MESSAGE, grounded=False, confidence=0.0,
                contexts=self._to_context_out(contexts), latency_ms=latency,
                guardrail_triggered="relevance",
            )

        if self.reranker is not None and settings.enable_reranker:
            with self._timed(latency, "reranking_ms"):
                reranked, elapsed_ms = self.reranker.rerank(query, contexts, settings.rerank_top_k)
                if elapsed_ms <= settings.reranker_latency_budget_ms:
                    contexts = reranked
                else:
                    logger.warning("Reranker exceeded latency budget, using un-reranked order", extra={
                        "elapsed_ms": elapsed_ms, "budget_ms": settings.reranker_latency_budget_ms,
                    })
                    contexts = contexts[: settings.rerank_top_k]
        else:
            contexts = contexts[: settings.rerank_top_k]

        with self._timed(latency, "generation_ms"):
            generated = self._generate_cached(query, contexts)

        with self._timed(latency, "guardrails_ms"):
            generated, grounding_decision = verify_grounding(generated, contexts)

        if not generated.grounded and grounding_decision.reason:
            logger.info("Grounding downgraded", extra={"reason": grounding_decision.reason})

        latency.total_ms = (time.perf_counter() - t_total) * 1000
        answer_text = generated.answer if generated.grounded or generated.answer else UNGROUNDED_MESSAGE

        logger.info("Request completed", extra={
            "request_id": request_id, "grounded": generated.grounded,
            "num_contexts": len(contexts), "total_ms": round(latency.total_ms, 1),
        })

        return QueryResponse(
            request_id=request_id,
            answer=answer_text,
            grounded=generated.grounded,
            confidence=generated.confidence,
            citations=generated.citations,
            contexts=self._to_context_out(contexts),
            latency_ms=latency,
            guardrail_triggered="grounding" if not generated.grounded else None,
        )

    # -- caching wrappers -----------------------------------------------

    def _retrieve_cached(self, query: str, top_k: int) -> list[RetrievedChunk]:
        key = hash_key("retrieval", query, top_k, RetrievalMode.HYBRID.value)
        cached = cache_get(key)
        if cached is not None:
            return [RetrievedChunk.model_validate(c) for c in cached]
        results = self.retriever.search(query, top_k=top_k, mode=RetrievalMode.HYBRID)
        cache_set(key, [r.model_dump() for r in results], expire=3600)
        return results

    def _generate_cached(self, query: str, contexts: list[RetrievedChunk]):
        key = hash_key("generation", query, [c.chunk_id for c in contexts])
        cached = cache_get(key)
        if cached is not None:
            from app.schemas.models import GeneratedAnswer
            return GeneratedAnswer.model_validate(cached)
        result = self.generator.generate(query, contexts)
        cache_set(key, result.model_dump(), expire=3600)
        return result

    # -- helpers -----------------------------------------------

    @staticmethod
    def _to_context_out(contexts: list[RetrievedChunk]) -> list[RetrievedContextOut]:
        return [
            RetrievedContextOut(
                chunk_id=c.chunk_id, text=c.text, score=c.score,
                source_query=c.metadata.get("source_query"),
            )
            for c in contexts
        ]

    @staticmethod
    def _error_response(request_id: str, latency: LatencyBreakdown, message: str,
                         transcript: str | None = None) -> QueryResponse:
        latency.total_ms = latency.stt_ms + latency.query_processing_ms
        return QueryResponse(
            request_id=request_id, transcript=transcript, answer=message,
            grounded=False, confidence=0.0, latency_ms=latency, error=message,
        )

    @staticmethod
    @contextmanager
    def _timed(latency: LatencyBreakdown, field: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            setattr(latency, field, (time.perf_counter() - start) * 1000)

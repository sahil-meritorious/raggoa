"""End-to-end pipeline tests using stub retriever/generator/STT so no real
models, indexes or API keys are required.
"""

from __future__ import annotations

import pytest

from app.core.config import settings
from app.generation.generator import FALLBACK_ANSWER
from app.orchestration.pipeline import RAGPipeline
from app.schemas.models import GeneratedAnswer, RetrievedChunk, TranscriptionResult
from app.stt.base import TranscriptionError


class StubRetriever:
    def __init__(self, results):
        self._results = results

    def search(self, query, top_k=None, mode=None, **kwargs):
        return self._results


class StubGenerator:
    def __init__(self, answer: GeneratedAnswer):
        self._answer = answer
        self.calls = 0

    def generate(self, query, contexts, **kwargs):
        self.calls += 1
        return self._answer


class StubSTT:
    def __init__(self, result=None, error=None):
        self._result = result
        self._error = error

    async def transcribe(self, audio, filename="audio.wav"):
        if self._error:
            raise self._error
        return self._result


HIGH_SCORE_CONTEXT = [RetrievedChunk(
    chunk_id="c1", text="मैनहट्टन परियोजना सफल रही", score=0.9,
    metadata={"doc_id": "d1", "is_selected_passage": True},
)]


@pytest.fixture(autouse=True)
def _reset_thresholds(monkeypatch):
    monkeypatch.setattr(settings, "min_retrieval_score", 0.35)
    monkeypatch.setattr(settings, "grounding_threshold", 0.1)
    monkeypatch.setattr(settings, "enable_cache", False)  # deterministic per-test behavior


@pytest.mark.asyncio
async def test_run_text_blocks_empty_query():
    retriever = StubRetriever([])
    generator = StubGenerator(FALLBACK_ANSWER)
    pipeline = RAGPipeline(retriever=retriever, generator=generator)

    response = await pipeline.run_text("")
    assert response.guardrail_triggered == "safety"
    assert generator.calls == 0


@pytest.mark.asyncio
async def test_run_text_blocks_low_retrieval_confidence():
    low_score = [RetrievedChunk(chunk_id="c1", text="x", score=0.01, metadata={})]
    retriever = StubRetriever(low_score)
    generator = StubGenerator(FALLBACK_ANSWER)
    pipeline = RAGPipeline(retriever=retriever, generator=generator)

    response = await pipeline.run_text("कोई भी सवाल")
    assert response.guardrail_triggered == "relevance"
    assert generator.calls == 0


@pytest.mark.asyncio
async def test_run_text_happy_path_returns_grounded_answer():
    retriever = StubRetriever(HIGH_SCORE_CONTEXT)
    answer = GeneratedAnswer(answer="मैनहट्टन परियोजना सफल रही", grounded=True, confidence=0.9, citations=[])
    generator = StubGenerator(answer)
    pipeline = RAGPipeline(retriever=retriever, generator=generator)

    response = await pipeline.run_text("मैनहट्टन परियोजना क्या थी?")
    assert response.grounded is True
    assert response.guardrail_triggered is None
    assert len(response.contexts) == 1
    assert generator.calls == 1


@pytest.mark.asyncio
async def test_run_text_downgrades_ungrounded_claim():
    retriever = StubRetriever(HIGH_SCORE_CONTEXT)
    fabricated = GeneratedAnswer(answer="completely unrelated fabricated nonsense", grounded=True, confidence=0.9)
    generator = StubGenerator(fabricated)
    pipeline = RAGPipeline(retriever=retriever, generator=generator)

    response = await pipeline.run_text("मैनहट्टन परियोजना क्या थी?")
    assert response.grounded is False
    assert response.guardrail_triggered == "grounding"


@pytest.mark.asyncio
async def test_run_audio_without_stt_provider_returns_error():
    pipeline = RAGPipeline(retriever=StubRetriever([]), generator=StubGenerator(FALLBACK_ANSWER), stt_provider=None)
    response = await pipeline.run_audio(b"\x00" * 100)
    assert response.error is not None


@pytest.mark.asyncio
async def test_run_audio_empty_transcription_returns_error():
    stt = StubSTT(result=TranscriptionResult(text="", is_empty=True, provider="stub"))
    pipeline = RAGPipeline(retriever=StubRetriever([]), generator=StubGenerator(FALLBACK_ANSWER), stt_provider=stt)
    response = await pipeline.run_audio(b"\x00" * 100)
    assert response.error is not None
    assert response.transcript == ""


@pytest.mark.asyncio
async def test_run_audio_stt_failure_returns_error():
    stt = StubSTT(error=TranscriptionError("provider down"))
    pipeline = RAGPipeline(retriever=StubRetriever([]), generator=StubGenerator(FALLBACK_ANSWER), stt_provider=stt)
    response = await pipeline.run_audio(b"\x00" * 100)
    assert response.error is not None


@pytest.mark.asyncio
async def test_run_audio_happy_path():
    stt = StubSTT(result=TranscriptionResult(text="मैनहट्टन परियोजना क्या थी?", is_empty=False, provider="stub"))
    retriever = StubRetriever(HIGH_SCORE_CONTEXT)
    answer = GeneratedAnswer(answer="मैनहट्टन परियोजना सफल रही", grounded=True, confidence=0.9)
    pipeline = RAGPipeline(retriever=retriever, generator=StubGenerator(answer), stt_provider=stt)

    response = await pipeline.run_audio(b"\x00" * 100)
    assert response.transcript == "मैनहट्टन परियोजना क्या थी?"
    assert response.grounded is True

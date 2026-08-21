"""API-layer tests. Builds a minimal FastAPI app around the real router with
a stub pipeline injected via dependency override -- this avoids app.main's
startup lifespan (which loads real models/indexes) so these tests run fast
and without any index/API-key dependency.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.deps import get_pipeline
from app.api.routes import router
from app.schemas.models import LatencyBreakdown, QueryResponse


class StubPipeline:
    def __init__(self, response: QueryResponse):
        self._response = response

    async def run_audio(self, audio, filename="audio.wav", top_k=None):
        return self._response

    async def run_text(self, query, top_k=None):
        return self._response


def _make_client(response: QueryResponse) -> TestClient:
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_pipeline] = lambda: StubPipeline(response)
    return TestClient(app)


def _ok_response() -> QueryResponse:
    return QueryResponse(
        request_id="test-id", answer="test answer", grounded=True, confidence=0.9,
        latency_ms=LatencyBreakdown(total_ms=42.0),
    )


def test_health_endpoint():
    client = _make_client(_ok_response())
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_query_text_returns_response():
    client = _make_client(_ok_response())
    resp = client.post("/api/query/text", json={"query": "मैनहट्टन परियोजना क्या थी?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "test answer"
    assert body["grounded"] is True


def test_query_text_rejects_empty_query():
    client = _make_client(_ok_response())
    resp = client.post("/api/query/text", json={"query": "   "})
    assert resp.status_code == 400


def test_query_text_rejects_missing_field():
    client = _make_client(_ok_response())
    resp = client.post("/api/query/text", json={})
    assert resp.status_code == 422  # pydantic validation error


def test_query_audio_rejects_empty_upload():
    client = _make_client(_ok_response())
    resp = client.post("/api/query", files={"audio": ("a.wav", b"", "audio/wav")})
    assert resp.status_code == 400


def test_query_audio_rejects_oversized_upload():
    client = _make_client(_ok_response())
    oversized = b"\x00" * (26 * 1024 * 1024)
    resp = client.post("/api/query", files={"audio": ("a.wav", oversized, "audio/wav")})
    assert resp.status_code == 413


def test_query_audio_happy_path():
    client = _make_client(_ok_response())
    resp = client.post("/api/query", files={"audio": ("a.wav", b"\x00" * 2000, "audio/wav")})
    assert resp.status_code == 200
    assert resp.json()["answer"] == "test answer"

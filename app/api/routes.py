"""HTTP API surface: voice endpoint (full pipeline) and a text-only endpoint
for exercising retrieval + generation independently of STT (section 19).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.core.logging import get_logger
from app.orchestration.pipeline import RAGPipeline
from app.schemas.models import QueryResponse, TextQueryRequest

from .deps import get_pipeline

logger = get_logger(__name__)
router = APIRouter()

MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25MB


@router.post("/query", response_model=QueryResponse)
async def query_audio(
    audio: UploadFile = File(...),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> QueryResponse:
    """Voice pipeline: audio -> STT -> retrieval -> generation -> grounded answer."""
    contents = await audio.read()
    if len(contents) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file too large (max 25MB).")
    if not contents:
        raise HTTPException(status_code=400, detail="Empty audio upload.")

    return await pipeline.run_audio(contents, filename=audio.filename or "audio.wav")


@router.post("/query/text", response_model=QueryResponse)
async def query_text(
    body: TextQueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> QueryResponse:
    """Debug/testing endpoint: exercises retrieval + generation without STT."""
    if not body.query or not body.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    return await pipeline.run_text(body.query, top_k=body.top_k)


@router.get("/health")
async def health() -> dict:
    return {"status": "ok"}

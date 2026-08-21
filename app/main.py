"""FastAPI application entry point.

All heavyweight components (embedding model, reranker model, FAISS/BM25
indexes, STT/LLM clients) are constructed exactly once at startup and kept
warm in `app.state` -- see section 15's "warm model instances" latency
guidance. Nothing per-request re-loads a model or re-reads an index off disk.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import settings
from app.core.logging import configure_logging, get_logger
from app.embeddings.provider import get_embedding_provider
from app.generation.generator import AnswerGenerator
from app.orchestration.pipeline import RAGPipeline
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import get_reranker
from app.stt.provider import SarvamSTTProvider

configure_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up: warming embedding model and loading indexes...")
    embedder = get_embedding_provider()

    retriever = HybridRetriever(embedder=embedder)
    try:
        retriever.load(settings.chunk_strategy)
    except FileNotFoundError as exc:
        logger.error("No index found -- run scripts/build_index.py first", extra={"error": str(exc)})
        raise

    reranker = get_reranker() if settings.enable_reranker else None
    generator = AnswerGenerator()
    stt_provider = SarvamSTTProvider() if settings.stt_provider == "sarvam" else None

    app.state.pipeline = RAGPipeline(
        retriever=retriever, generator=generator, stt_provider=stt_provider, reranker=reranker,
    )
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down.")


app = FastAPI(title="Voice RAG -- HH Goa 2026", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # demo-scope; tighten to a specific origin for production deployment
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")

_frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if _frontend_dir.exists():
    app.mount("/", StaticFiles(directory=_frontend_dir, html=True), name="frontend")

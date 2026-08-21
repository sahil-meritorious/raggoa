"""Shared typed data contracts used across ingestion, retrieval, generation and the API."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

class Passage(BaseModel):
    """A single retrieval passage attached to a source query, in its original order."""

    passage_id: str
    text: str
    text_en: str | None = None
    is_selected: bool = False
    rank: int


class NormalizedDocument(BaseModel):
    """One MSMARCO-XI record normalized into the internal document representation."""

    doc_id: str
    query: str
    query_en: str | None = None
    answers: list[str] = Field(default_factory=list)
    passages: list[Passage] = Field(default_factory=list)
    language: str
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

class ChunkStrategy(str, Enum):
    FIXED = "fixed"
    SENTENCE = "sentence"
    SEMANTIC = "semantic"


class Chunk(BaseModel):
    """A retrievable unit of text produced by a chunking strategy."""

    chunk_id: str
    doc_id: str
    text: str
    language: str
    source_query: str
    source_passage_id: str
    chunk_strategy: str
    chunk_index: int
    is_selected_passage: bool = False
    answer_overlap: bool = False


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

class RetrievedChunk(BaseModel):
    """A chunk returned by any retriever, with a provider-agnostic score."""

    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalMode(str, Enum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"


# ---------------------------------------------------------------------------
# Speech-to-text
# ---------------------------------------------------------------------------

class TranscriptionResult(BaseModel):
    text: str
    language: str | None = None
    confidence: float | None = None
    is_empty: bool = False
    provider: str = ""
    raw: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

class Citation(BaseModel):
    chunk_id: str
    relevance: float


class GeneratedAnswer(BaseModel):
    answer: str
    grounded: bool
    confidence: float
    citations: list[Citation] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------

class GuardrailDecision(BaseModel):
    allowed: bool
    reason: str = ""
    stage: str = ""


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

class LatencyBreakdown(BaseModel):
    stt_ms: float = 0.0
    query_processing_ms: float = 0.0
    retrieval_ms: float = 0.0
    reranking_ms: float = 0.0
    generation_ms: float = 0.0
    guardrails_ms: float = 0.0
    total_ms: float = 0.0


class RetrievedContextOut(BaseModel):
    chunk_id: str
    text: str
    score: float
    source_query: str | None = None


class QueryResponse(BaseModel):
    request_id: str
    transcript: str | None = None
    answer: str
    grounded: bool
    confidence: float
    citations: list[Citation] = Field(default_factory=list)
    contexts: list[RetrievedContextOut] = Field(default_factory=list)
    latency_ms: LatencyBreakdown
    guardrail_triggered: str | None = None
    error: str | None = None


class TextQueryRequest(BaseModel):
    query: str
    top_k: int | None = None

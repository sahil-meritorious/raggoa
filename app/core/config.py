"""Centralized, typed application configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Speech-to-text ---
    stt_provider: str = "sarvam"
    sarvam_api_key: str = ""
    elevenlabs_api_key: str = ""

    # --- LLM generation (Groq: free-tier inference) ---
    llm_provider: str = "groq"
    groq_api_key: str = ""
    # llama-3.3-70b-versatile was deprecated/removed from Groq's catalog
    # after this was originally written -- verified against `client.models.list()`
    # on 2026-08-21 and switched to a currently-served model that supports
    # JSON mode (qwen3.6-27b, also tested, rejects this project's JSON schema).
    llm_model: str = "openai/gpt-oss-20b"
    # Kept small deliberately -- output tokens are generated sequentially, so
    # this is the single biggest lever on generation latency. 220 is enough
    # for a concise answer (brief rule 4) plus JSON structure/citations;
    # measured impact documented in README's latency section.
    llm_max_tokens: int = 220

    # --- Embeddings ---
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_batch_size: int = 64

    # --- Dataset / language ---
    dataset_language: str = "hi"

    # --- Vector DB / retrieval ---
    vector_db_path: Path = PROJECT_ROOT / "indexes"
    data_dir: Path = PROJECT_ROOT / "data"
    top_k: int = 10
    rerank_top_k: int = 5
    dense_weight: float = 0.5
    bm25_weight: float = 0.5
    rrf_k: int = 60
    # Measured ~2000ms per request for cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
    # on this deployment's 4-core CPU (scripts/benchmark_latency.py) -- an order
    # of magnitude over the reranker_latency_budget_ms below and the <200ms
    # end-to-end target. Disabled by default for that measured reason; flip to
    # true on hardware with GPU/AVX512 inference where it actually fits budget.
    enable_reranker: bool = False
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    reranker_latency_budget_ms: float = 120.0

    # --- Chunking (selected strategy, tuned via scripts/compare_chunking.py) ---
    chunk_strategy: str = "sentence"
    chunk_size_tokens: int = 256
    chunk_overlap_tokens: int = 64
    sentence_window: int = 4
    sentence_overlap: int = 1
    semantic_similarity_threshold: float = 0.55

    # --- Guardrails ---
    # NOTE on this value: it is on the Reciprocal Rank Fusion score scale
    # (~0-0.033 for rrf_k=60 with 2 fused lists), NOT raw cosine similarity --
    # see README "Guardrails" section for the empirical tuning behind this
    # number and an honest discussion of its limits at this corpus scale.
    min_retrieval_score: float = 0.02
    grounding_threshold: float = 0.45
    max_query_length: int = 500

    # --- Caching ---
    enable_cache: bool = True
    cache_dir: Path = PROJECT_ROOT / "data" / "cache"

    # --- Observability ---
    log_level: str = "INFO"
    request_timeout_s: float = 20.0

    @property
    def index_dir(self) -> Path:
        return self.vector_db_path


settings = Settings()

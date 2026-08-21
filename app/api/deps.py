"""FastAPI dependency accessors -- pull the process-wide pipeline instance
(built once at startup in app/main.py) out of application state.
"""

from __future__ import annotations

from fastapi import Request

from app.orchestration.pipeline import RAGPipeline


def get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline

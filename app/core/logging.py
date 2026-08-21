"""Structured JSON logging with request-id propagation for observability."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
import time
from typing import Any

from app.core.config import settings

_request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

# Fields never written to logs even if present in `extra`.
_SENSITIVE_KEYS = {"api_key", "audio_bytes", "authorization", "raw_transcript_audio"}


def set_request_id(request_id: str) -> None:
    _request_id_ctx.set(request_id)


def get_request_id() -> str:
    return _request_id_ctx.get()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", get_request_id()),
        }
        for key, value in record.__dict__.items():
            if key in _SENSITIVE_KEYS:
                continue
            if key.startswith("_") or key in payload or key in logging.LogRecord.__dict__:
                continue
            if key in ("args", "msg", "exc_info", "exc_text", "stack_info", "created", "msecs",
                       "relativeCreated", "levelno", "name", "pathname", "filename", "module",
                       "lineno", "funcName", "process", "processName", "thread", "threadName", "taskName"):
                continue
            payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging() -> None:
    root = logging.getLogger()
    root.setLevel(settings.log_level)
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)

"""Sarvam speech-to-text integration.

API contract (verified against https://docs.sarvam.ai):
    POST https://api.sarvam.ai/speech-to-text
    header: api-subscription-key: <SARVAM_API_KEY>
    multipart fields: file, model="saaras:v3", language_code, mode

`mode="transcribe"` is used deliberately (not "translate"): it returns the
transcript in the original spoken language, which is what section 10 of the
brief requires ("preservation of Hindi text", "preservation of
English/Hinglish terms") -- "translate" mode would silently convert every
Hindi utterance to English, discarding exactly the linguistic distinction the
task cares about. `language_code="unknown"` requests auto-detection so
Hindi, English and Hinglish input all work without the caller pre-declaring
a language, and `language_probability` (when present) is surfaced as our
confidence signal for the low-confidence-transcription guardrail.
"""

from __future__ import annotations

import httpx

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.models import TranscriptionResult
from app.stt.base import SpeechToTextProvider, TranscriptionError

logger = get_logger(__name__)

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"


class SarvamSTTProvider(SpeechToTextProvider):
    def __init__(self, api_key: str | None = None, model: str = "saaras:v3",
                 language_code: str = "unknown", timeout_s: float | None = None):
        self.api_key = api_key or settings.sarvam_api_key
        self.model = model
        self.language_code = language_code
        self.timeout_s = timeout_s or settings.request_timeout_s

    async def transcribe(self, audio: bytes, filename: str = "audio.wav") -> TranscriptionResult:
        if not audio or len(audio) < 100:  # smaller than any real audio header
            logger.info("Empty/near-empty audio submitted for transcription")
            return TranscriptionResult(text="", is_empty=True, provider="sarvam")

        if not self.api_key:
            raise TranscriptionError(
                "SARVAM_API_KEY is not configured. Set it in .env before using voice input."
            )

        headers = {"api-subscription-key": self.api_key}
        data = {"model": self.model, "language_code": self.language_code, "mode": "transcribe"}
        files = {"file": (filename, audio)}

        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                response = await client.post(SARVAM_STT_URL, headers=headers, data=data, files=files)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            logger.error("Sarvam STT request failed", extra={
                "status_code": exc.response.status_code, "body": exc.response.text[:300],
            })
            raise TranscriptionError(f"Sarvam STT failed with status {exc.response.status_code}") from exc
        except httpx.RequestError as exc:
            logger.error("Sarvam STT network error", extra={"error": str(exc)})
            raise TranscriptionError("Sarvam STT network error") from exc

        payload = response.json()
        transcript = (payload.get("transcript") or "").strip()
        return TranscriptionResult(
            text=transcript,
            language=payload.get("language_code"),
            confidence=payload.get("language_probability"),
            is_empty=not transcript,
            provider="sarvam",
            raw={"request_id": payload.get("request_id")},
        )

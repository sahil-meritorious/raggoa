"""Speech-to-text provider interface. Swappable so the orchestration layer
never depends on a specific vendor (Sarvam here; ElevenLabs would implement
the same interface).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.schemas.models import TranscriptionResult


class SpeechToTextProvider(ABC):
    @abstractmethod
    async def transcribe(self, audio: bytes, filename: str = "audio.wav") -> TranscriptionResult:
        """Transcribe raw audio bytes. Must never raise for empty/invalid audio --
        return a `TranscriptionResult` with `is_empty=True` or a low/None
        confidence instead, so callers can guardrail on the result uniformly.
        """


class TranscriptionError(RuntimeError):
    """Raised only for provider-level failures the caller cannot recover from
    (auth failure, network failure) -- not for empty/low-confidence audio,
    which is a valid (non-exceptional) `TranscriptionResult`.
    """

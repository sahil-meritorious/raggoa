import httpx
import pytest

from app.stt.base import TranscriptionError
from app.stt.provider import SarvamSTTProvider


@pytest.mark.asyncio
async def test_transcribe_empty_audio_returns_empty_result():
    provider = SarvamSTTProvider(api_key="fake-key")
    result = await provider.transcribe(b"", filename="a.wav")
    assert result.is_empty is True
    assert result.text == ""


@pytest.mark.asyncio
async def test_transcribe_tiny_audio_treated_as_empty():
    provider = SarvamSTTProvider(api_key="fake-key")
    result = await provider.transcribe(b"\x00" * 10)
    assert result.is_empty is True


@pytest.mark.asyncio
async def test_transcribe_without_api_key_raises():
    provider = SarvamSTTProvider(api_key="")
    with pytest.raises(TranscriptionError):
        await provider.transcribe(b"\x00" * 2000)


@pytest.mark.asyncio
async def test_transcribe_handles_http_error(monkeypatch):
    provider = SarvamSTTProvider(api_key="fake-key")

    def fail(*args, **kwargs):
        request = httpx.Request("POST", "https://api.sarvam.ai/speech-to-text")
        response = httpx.Response(500, text="server error", request=request)
        raise httpx.HTTPStatusError("server error", request=request, response=response)

    async def mock_post(self, *args, **kwargs):
        fail()

    monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)
    with pytest.raises(TranscriptionError):
        await provider.transcribe(b"\x00" * 2000)


@pytest.mark.asyncio
async def test_transcribe_parses_successful_response(monkeypatch):
    provider = SarvamSTTProvider(api_key="fake-key")

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"transcript": "यह परीक्षण है", "language_code": "hi-IN",
                     "language_probability": 0.95, "request_id": "req-1"}

    async def mock_post(self, *args, **kwargs):
        return FakeResponse()

    monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)
    result = await provider.transcribe(b"\x00" * 2000)
    assert result.text == "यह परीक्षण है"
    assert result.confidence == 0.95
    assert result.is_empty is False

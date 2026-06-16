"""Tests for speech_to_text (Parakeet STT) — uses httpx MockTransport via DI."""
import pytest
import httpx
from main import speech_to_text


def _make_client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=10)


@pytest.mark.asyncio
async def test_stt_sends_audio_and_returns_text():
    fake_audio = b"\x00\x01\x02OggS\x00\x02" * 100
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["content_type"] = request.headers.get("content-type", "")
        assert fake_audio[:8] in request.content
        return httpx.Response(200, json={"text": "merhaba dünya"})

    async with _make_client(handler) as client:
        text = await speech_to_text(fake_audio, "ogg", "http://parakeet:5000", retries=1, client=client)
    assert text == "merhaba dünya"
    assert captured["url"] == "http://parakeet:5000/transcribe"
    assert "multipart/form-data" in captured["content_type"]


@pytest.mark.asyncio
async def test_stt_raises_on_empty_response():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "   "})

    async with _make_client(handler) as client:
        with pytest.raises(ValueError, match="empty"):
            await speech_to_text(b"audio", "ogg", "http://x:5000", retries=1, client=client)


@pytest.mark.asyncio
async def test_stt_raises_on_500():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    async with _make_client(handler) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await speech_to_text(b"audio", "ogg", "http://x:5000", retries=1, client=client)


@pytest.mark.asyncio
async def test_stt_retries_on_transient_error():
    """5xx triggers retry; succeeds on 2nd attempt."""
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] < 2:
            return httpx.Response(503, json={"error": "starting"})
        return httpx.Response(200, json={"text": "ok"})

    async with _make_client(handler) as client:
        text = await speech_to_text(b"audio", "ogg", "http://x:5000", retries=3, client=client)
    assert text == "ok"
    assert call_count["n"] == 2


@pytest.mark.asyncio
async def test_stt_does_not_retry_on_400():
    """4xx is a client error — should not retry."""
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        return httpx.Response(400, json={"error": "bad audio"})

    async with _make_client(handler) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await speech_to_text(b"audio", "ogg", "http://x:5000", retries=3, client=client)
    assert call_count["n"] == 1

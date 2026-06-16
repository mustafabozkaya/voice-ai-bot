"""Tests for text_to_speech (Kokoro) — uses httpx MockTransport via DI."""
import json
import pytest
import httpx
from main import text_to_speech


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=10)


@pytest.mark.asyncio
async def test_tts_uses_api_tts_endpoint():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"RIFF" + b"\x00" * 200)

    async with _client(handler) as c:
        audio = await text_to_speech("hello", "http://kokoro:8300", "af_heart", 1.0, retries=1, client=c)
    assert len(audio) == 204
    assert captured["url"] == "http://kokoro:8300/api/tts"
    assert captured["body"]["text"] == "hello"
    assert captured["body"]["voice"] == "af_heart"
    assert captured["body"]["speed"] == 1.0


@pytest.mark.asyncio
async def test_tts_strips_trailing_slash_in_url():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(200, content=b"RIFF" + b"\x00" * 200)

    async with _client(handler) as c:
        await text_to_speech("x", "http://kokoro:8300/", "af_heart", 1.0, retries=1, client=c)
    assert captured["url"] == "http://kokoro:8300/api/tts"


@pytest.mark.asyncio
async def test_tts_rejects_empty_text():
    with pytest.raises(ValueError, match="empty"):
        await text_to_speech("", "http://x", "af_heart", 1.0, retries=1)


@pytest.mark.asyncio
async def test_tts_rejects_whitespace_only_text():
    with pytest.raises(ValueError, match="empty"):
        await text_to_speech("   \n  ", "http://x", "af_heart", 1.0, retries=1)


@pytest.mark.asyncio
async def test_tts_rejects_tiny_payload():
    """Defends against truncated/broken audio response."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"hi")  # 2 bytes — too small

    async with _client(handler) as c:
        with pytest.raises(ValueError, match="suspiciously small"):
            await text_to_speech("hello", "http://x", "af_heart", 1.0, retries=1, client=c)


@pytest.mark.asyncio
async def test_tts_passes_speed_param():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"RIFF" + b"\x00" * 200)

    async with _client(handler) as c:
        await text_to_speech("x", "http://k", "af_heart", 1.5, retries=1, client=c)
    assert captured["body"]["speed"] == 1.5

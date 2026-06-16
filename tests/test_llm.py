"""Tests for llm_respond (Ollama) — uses httpx MockTransport via DI."""
import json
import pytest
import httpx
from main import llm_respond


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=10)


@pytest.mark.asyncio
async def test_llm_sends_correct_payload():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "Merhaba!"}})

    async with _client(handler) as c:
        reply = await llm_respond("selam", "http://ollama:11434", "qwen3.5_2b_Q5k_m:latest", "tr", retries=1, client=c)
    assert reply == "Merhaba!"
    assert captured["url"] == "http://ollama:11434/api/chat"
    assert captured["body"]["model"] == "qwen3.5_2b_Q5k_m:latest"
    assert captured["body"]["stream"] is False
    assert captured["body"]["messages"][0]["role"] == "system"
    assert "Türkçe" in captured["body"]["messages"][0]["content"]
    assert captured["body"]["messages"][1]["content"] == "selam"


@pytest.mark.asyncio
async def test_llm_uses_english_system_for_en():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": "Hi"}})

    async with _client(handler) as c:
        await llm_respond("hi", "http://o", "m", "en", retries=1, client=c)
    assert "helpful" in captured["body"]["messages"][0]["content"]


@pytest.mark.asyncio
async def test_llm_raises_on_empty_content():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": ""}})

    async with _client(handler) as c:
        with pytest.raises(ValueError, match="empty"):
            await llm_respond("x", "http://o", "m", "tr", retries=1, client=c)


@pytest.mark.asyncio
async def test_llm_strips_whitespace():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "  hello  \n"}})

    async with _client(handler) as c:
        reply = await llm_respond("x", "http://o", "m", "en", retries=1, client=c)
    assert reply == "hello"


@pytest.mark.asyncio
async def test_llm_retries_on_5xx():
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] < 2:
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json={"message": {"content": "recovered"}})

    async with _client(handler) as c:
        reply = await llm_respond("x", "http://o", "m", "en", retries=3, client=c)
    assert reply == "recovered"
    assert call_count["n"] == 2

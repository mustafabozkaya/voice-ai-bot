"""Tests for _post_with_retry — exponential backoff on transient errors."""
import pytest
import httpx
from main import _post_with_retry


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=10)


@pytest.mark.asyncio
async def test_retry_succeeds_after_transient_failure():
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] < 3:
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(200, json={"ok": True})

    async with _client(handler) as c:
        resp = await _post_with_retry(c, "http://x/y", retries=3, json={"k": "v"})
    assert resp.status_code == 200
    assert call_count["n"] == 3


@pytest.mark.asyncio
async def test_retry_gives_up_after_max_attempts():
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        return httpx.Response(500, text="boom")

    async with _client(handler) as c:
        with pytest.raises(httpx.HTTPStatusError):
            await _post_with_retry(c, "http://x/y", retries=3, json={})
    assert call_count["n"] == 3


@pytest.mark.asyncio
async def test_no_retry_on_4xx():
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        return httpx.Response(404, text="not found")

    async with _client(handler) as c:
        with pytest.raises(httpx.HTTPStatusError):
            await _post_with_retry(c, "http://x/y", retries=3, json={})
    assert call_count["n"] == 1

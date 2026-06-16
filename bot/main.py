"""
Telegram Voice AI Bot
Pipeline: Voice (Telegram) -> Parakeet STT -> Ollama LLM -> Kokoro TTS -> Voice (Telegram)

Production-ready: Pydantic config, retry, structured logging, healthcheck server.
"""
from __future__ import annotations

import asyncio
import io
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import httpx
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

# ─── Structured logging ───────────────────────────────────────────────
class JSONFormatter(logging.Formatter):
    """Minimal JSON log formatter for log aggregation."""
    def format(self, record: logging.LogRecord) -> str:
        import json
        payload = {
            "ts": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    log_level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    if os.getenv("LOG_FORMAT", "plain") == "json":
        handler.setFormatter(JSONFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(log_level)
    # Silence noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("telegram").setLevel(logging.INFO)


logger = logging.getLogger("voice-bot")


# ─── Config (Pydantic) ────────────────────────────────────────────────
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    telegram_bot_token: str = Field(..., min_length=10)
    ollama_url: str = "http://localhost:11434"
    kokoro_url: str = "http://localhost:8300"
    parakeet_url: str = "http://localhost:5000"
    bot_language: str = "tr"
    ollama_model: str = "qwen3.5_2b_Q5k_m:latest"
    log_level: str = "INFO"
    healthcheck_host: str = "0.0.0.0"
    healthcheck_port: int = 8080
    # TTS voice is independent of bot language — Kokoro doesn't support Turkish.
    # English voice reads Turkish text with English phonemes (acceptable tradeoff).
    tts_voice: str = "af_heart"
    tts_speed: float = 1.0
    # Timeouts
    stt_timeout_s: float = 120.0
    llm_timeout_s: float = 120.0
    tts_timeout_s: float = 120.0
    # Retry
    max_retries: int = 3

    @field_validator("bot_language")
    @classmethod
    def _lang(cls, v: str) -> str:
        v = v.lower().strip()
        if v not in ("tr", "en"):
            raise ValueError(f"bot_language must be 'tr' or 'en', got: {v}")
        return v


def load_settings() -> Settings:
    try:
        return Settings()  # type: ignore[call-arg]
    except Exception as e:
        print(f"FATAL: invalid configuration: {e}", file=sys.stderr)
        raise SystemExit(1)


# ─── HTTP client with retry ───────────────────────────────────────────
# 5xx + connection errors + timeouts are transient. 4xx are not.
TRANSIENT_EXC = (
    httpx.TransportError,
    httpx.TimeoutException,
    httpx.HTTPStatusError,
)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return isinstance(exc, (httpx.TransportError, httpx.TimeoutException))


def _should_retry(exc: BaseException) -> bool:
    """Retry on transport errors, timeouts, and 5xx server errors."""
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return False


async def _post_with_retry(
    client: httpx.AsyncClient, url: str, *, retries: int, **kwargs
) -> httpx.Response:
    """POST with exponential backoff on transient errors.

    Raises:
        httpx.HTTPStatusError: 4xx (client error, no retry) or 5xx after exhaustion
        httpx.TransportError/TimeoutException: after all retries exhausted
    """
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(retries),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
        retry=retry_if_exception(_should_retry),
        reraise=True,
    ):
        with attempt:
            resp = await client.post(url, **kwargs)
            if resp.status_code >= 400:
                resp.raise_for_status()  # 5xx → retry, 4xx → propagate
            return resp
    # Unreachable: AsyncRetrying always raises or returns.
    raise RuntimeError("_post_with_retry exited without returning or raising")


# ─── STT: Parakeet via REST ───────────────────────────────────────────
async def _stt_post(client: httpx.AsyncClient, voice_bytes: bytes, file_ext: str, parakeet_url: str, retries: int) -> str:
    """Inner STT — assumes `client` is already inside an `async with` block."""
    files = {"file": (f"audio.{file_ext}", io.BytesIO(voice_bytes), "audio/ogg")}
    resp = await _post_with_retry(
        client,
        f"{parakeet_url.rstrip('/')}/transcribe",
        files=files,
        retries=retries,
    )
    resp.raise_for_status()
    text = resp.json().get("text", "").strip()
    if not text:
        raise ValueError("STT returned empty text")
    return text


async def speech_to_text(
    voice_bytes: bytes,
    file_ext: str,
    parakeet_url: str,
    timeout_s: float = 120.0,
    retries: int = 3,
    client: Optional[httpx.AsyncClient] = None,
) -> str:
    """Send audio to parakeet STT service, get text back. Pass `client` for testing."""
    if client is not None:
        return await _stt_post(client, voice_bytes, file_ext, parakeet_url, retries)
    async with httpx.AsyncClient(timeout=timeout_s) as c:
        return await _stt_post(c, voice_bytes, file_ext, parakeet_url, retries)


# ─── LLM: Ollama ──────────────────────────────────────────────────────
SYSTEM_PROMPTS = {
    "tr": (
        "Sen yardımsever bir Türkçe yapay zeka asistanısın. "
        "Kısa, net ve doğal cevaplar ver. Samimi ol, argo veya küfür kullanma."
    ),
    "en": (
        "You are a helpful AI assistant. "
        "Respond in a natural, concise way. Be friendly, avoid profanity."
    ),
}


async def _llm_post(client: httpx.AsyncClient, text: str, ollama_url: str, model: str, language: str, retries: int) -> str:
    """Inner LLM — assumes `client` is already inside an `async with` block."""
    system = SYSTEM_PROMPTS.get(language, SYSTEM_PROMPTS["en"])
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
        "stream": False,
        "options": {"temperature": 0.7, "top_p": 0.9, "num_predict": 512},
    }
    resp = await _post_with_retry(
        client,
        f"{ollama_url.rstrip('/')}/api/chat",
        json=payload,
        retries=retries,
    )
    resp.raise_for_status()
    reply = resp.json().get("message", {}).get("content", "").strip()
    if not reply:
        raise ValueError("LLM returned empty content")
    return reply


async def llm_respond(
    text: str,
    ollama_url: str,
    model: str,
    language: str,
    timeout_s: float = 120.0,
    retries: int = 3,
    client: Optional[httpx.AsyncClient] = None,
) -> str:
    """Call Ollama chat endpoint, return reply text. Pass `client` for testing."""
    if client is not None:
        return await _llm_post(client, text, ollama_url, model, language, retries)
    async with httpx.AsyncClient(timeout=timeout_s) as c:
        return await _llm_post(c, text, ollama_url, model, language, retries)


# ─── TTS: Kokoro via REST ─────────────────────────────────────────────
async def _tts_post(client: httpx.AsyncClient, text: str, kokoro_url: str, voice: str, speed: float, retries: int) -> bytes:
    """Inner TTS — assumes `client` is already inside an `async with` block."""
    if not text.strip():
        raise ValueError("TTS input text is empty")
    payload = {"text": text, "voice": voice, "speed": speed}
    resp = await _post_with_retry(
        client,
        f"{kokoro_url.rstrip('/')}/api/tts",
        json=payload,
        retries=retries,
    )
    resp.raise_for_status()
    if len(resp.content) < 100:
        raise ValueError(f"TTS returned suspiciously small payload: {len(resp.content)} bytes")
    return resp.content


async def text_to_speech(
    text: str,
    kokoro_url: str,
    voice: str = "af_heart",
    speed: float = 1.0,
    timeout_s: float = 120.0,
    retries: int = 3,
    client: Optional[httpx.AsyncClient] = None,
) -> bytes:
    """Call Kokoro TTS service, return WAV audio bytes. Pass `client` for testing."""
    if client is not None:
        return await _tts_post(client, text, kokoro_url, voice, speed, retries)
    async with httpx.AsyncClient(timeout=timeout_s) as c:
        return await _tts_post(c, text, kokoro_url, voice, speed, retries)


# ─── Telegram handlers ────────────────────────────────────────────────
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "🖐️ Merhaba! Ben sesli AI asistanım.\n"
        "Bana ses gönder, sana sesle cevap vereyim.\n\n"
        "Kullanım: Mikrofon butonuna bas, konuş, gönder."
    )


async def voice_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Full pipeline: voice -> text -> reply text -> voice."""
    settings: Settings = context.application.bot_data["settings"]
    voice = update.message.voice
    if not voice:
        return

    user = update.effective_user
    logger.info("voice_received user=%s id=%s", user.first_name if user else "?", user.id if user else "?")

    # 1. Download
    await update.message.reply_text("🎧 Sesini dinliyorum...")
    try:
        tg_file = await context.bot.get_file(voice.file_id)
        voice_bytes = bytes(await tg_file.download_as_bytearray())
        if not voice_bytes:
            raise RuntimeError("empty file")
    except Exception as e:
        logger.error("download_failed err=%s", e)
        await update.message.reply_text("❌ Ses indirilemedi, tekrar dene.")
        return

    # 2. STT
    try:
        text = await speech_to_text(
            voice_bytes, "ogg", settings.parakeet_url,
            settings.stt_timeout_s, settings.max_retries,
        )
        logger.info("stt_ok text=%r", text[:80])
    except Exception as e:
        logger.error("stt_failed err=%s", e)
        await update.message.reply_text("❌ Ses tanıma başarısız, tekrar dene.")
        return

    if len(text.strip()) < 2:
        await update.message.reply_text("🤔 Söylediğini anlayamadım, tekrar dene.")
        return

    await update.message.reply_text(f"💬 {text}")

    # 3. LLM
    await update.message.reply_text("🧠 Düşünüyorum...")
    try:
        reply = await llm_respond(
            text, settings.ollama_url, settings.ollama_model,
            settings.bot_language, settings.llm_timeout_s, settings.max_retries,
        )
        logger.info("llm_ok reply=%r", reply[:80])
    except Exception as e:
        logger.error("llm_failed err=%s", e)
        await update.message.reply_text("❌ AI cevap üretemedi, tekrar dene.")
        return

    # 4. TTS — fallback to text-only if audio fails
    try:
        audio = await text_to_speech(
            reply, settings.kokoro_url, settings.tts_voice, settings.tts_speed,
            settings.tts_timeout_s, settings.max_retries,
        )
        logger.info("tts_ok bytes=%d", len(audio))
        await update.message.reply_voice(voice=io.BytesIO(audio), caption=reply)
    except Exception as e:
        logger.error("tts_failed err=%s — sending text fallback", e)
        await update.message.reply_text(reply)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.exception("unhandled_error update=%s", update)


# ─── Healthcheck (aiohttp sidecar) ───────────────────────────────────
@asynccontextmanager
async def _healthcheck_server(host: str, port: int):
    """Tiny HTTP server for Docker healthcheck."""
    from aiohttp import web

    is_ready = {"ok": False}

    async def healthz(_: "web.Request") -> "web.Response":
        return web.json_response({"status": "ok" if is_ready["ok"] else "starting"})

    async def readyz(_: "web.Request") -> "web.Response":
        return web.json_response({"status": "ok" if is_ready["ok"] else "not_ready"}, status=200 if is_ready["ok"] else 503)

    app = web.Application()
    app.router.add_get("/health", healthz)
    app.router.add_get("/ready", readyz)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host=host, port=port)
    await site.start()
    logger.info("healthcheck_listen host=%s port=%d", host, port)
    try:
        yield is_ready
    finally:
        await runner.cleanup()


# ─── Main ─────────────────────────────────────────────────────────────
async def run() -> None:
    settings = load_settings()
    setup_logging(settings.log_level)
    logger.info("starting token=*** model=%s lang=%s", settings.ollama_model, settings.bot_language)

    # Build bot
    app = Application.builder().token(settings.telegram_bot_token).build()
    app.bot_data["settings"] = settings
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(MessageHandler(filters.VOICE, voice_handler))
    app.add_error_handler(error_handler)

    # Start healthcheck sidecar
    async with _healthcheck_server(settings.healthcheck_host, settings.healthcheck_port) as ready_flag:
        async with app:
            await app.start()
            ready_flag["ok"] = True
            logger.info("bot_ready")
            # Block until the bot stops
            await app.updater.start_polling(allowed_updates=Update.ALL_TYPES)
            # Keep running until signal
            stop_event = asyncio.Event()
            try:
                await stop_event.wait()  # block forever
            except asyncio.CancelledError:
                pass
            finally:
                await app.updater.stop()
                await app.stop()


def main() -> None:
    try:
        asyncio.run(run())
    except (KeyboardInterrupt, SystemExit):
        logger.info("shutdown_complete")


if __name__ == "__main__":
    main()

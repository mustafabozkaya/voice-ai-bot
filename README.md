# Voice AI Telegram Bot

Production-grade Telegram voice AI bot: **voice → STT → LLM → TTS → voice**, all running locally with GPU acceleration.

```
Telegram User
    ↓ voice message
Telegram Bot (Python, PTB v22)
    ↓ audio bytes
Parakeet STT (Docker :5000)  → text
    ↓ text
Ollama LLM (Host :11434)  → reply text
    ↓ text
Kokoro TTS (Docker :8300)  → audio bytes
    ↓ voice message
Telegram User
```

## Architecture

- **Telegram Bot** — `python-telegram-bot v22`, aiohttp healthcheck sidecar, Pydantic config
- **Parakeet STT** — `nano-parakeet` (NVIDIA TDT 0.6B, ~1.2GB, Turkish/25-lang ASR)
- **Ollama LLM** — host installation, `qwen3.5_2b_Q5k_m` (Q5 quantized, fast on RTX 3070)
- **Kokoro TTS** — `neosun/kokoro-tts` (Kokoro-82M, 54 voices, 9 languages, OpenAI-compatible)

## Production Features

- ✅ **Pydantic Settings** config validation (token, language, timeouts)
- ✅ **Tenacity retry** on 5xx + transient errors (4xx fails fast)
- ✅ **Structured logging** (JSON or plain)
- ✅ **Healthcheck** sidecar on :8080 (`/health`, `/ready`)
- ✅ **Non-root user** + HEALTHCHECK in both Dockerfiles
- ✅ **DI pattern** — `client` parameter for httpx (testable with MockTransport)
- ✅ **25 pytest tests** — settings, STT, LLM, TTS, retry behavior

## Quick Start

### 1. Prerequisites

- Docker Desktop with NVIDIA Container Toolkit
- Host Ollama: `ollama pull qwen3.5_2b_Q5k_m`
- Telegram bot token from @BotFather

### 2. Configure

```bash
cp .env.example .env
# Edit .env: set TELEGRAM_BOT_TOKEN
```

### 3. Run

```bash
docker compose up -d --build
docker compose logs -f bot
```

### 4. Test

Open Telegram, send a voice message to your bot. The bot should reply with voice.

## Local Development

```bash
python -m venv .venv-test
source .venv-test/Scripts/activate  # Git Bash
pip install -r requirements-test.txt -r bot/requirements.txt
pytest tests/ -v
```

## CI/CD

GitHub Actions runs on every push to `main`:
- `pytest` matrix on Python 3.11 + 3.12
- `docker compose config` validation
- `ruff` lint

See `.github/workflows/ci.yml`.

## Service URLs

| Service | Port | Healthcheck | Notes |
|---------|------|-------------|-------|
| Bot | 8080 | `/health`, `/ready` | aiohttp sidecar |
| Parakeet STT | 5000 | `/health` | FastAPI, ~1.2GB model |
| Kokoro TTS | 8300 | `/api/models` | FastAPI, ~340MB model |
| Ollama | 11434 | (host) | LLM inference |

## Notes

- Ollama runs on the host, not in a container (uses host GPU directly)
- `host.docker.internal` lets containers reach host Ollama
- Kokoro doesn't support Turkish TTS — uses English voice `af_heart` (text will be spoken with English phonemes)
- First run downloads ~1.5GB of model weights; subsequent runs use cached volume

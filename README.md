# Voice AI Telegram Bot

Pipeline: Telegram Voice → Parakeet STT → Gemma4 LLM (Ollama) → Kokoro TTS → Telegram Voice

## Mimari

```
Telegram User
    ↓ voice message
Telegram Bot (Python)
    ↓ audio bytes
Parakeet STT (Docker :5000)  → text
    ↓ text
Gemma4:e2b (Host Ollama :11434) → reply text
    ↓ text
Kokoro TTS (Docker :8880) → audio bytes
    ↓ voice message
Telegram User
```

## Kurulum

### 1. Telegram Bot Token
- Telegram'da @BotFather'a git
- `/newbot` → isim ver → token al
- `.env` dosyasına yaz:
  ```bash
  cp .env.example .env
  # .env dosyasını düzenle, TELEGRAM_BOT_TOKEN=xyz
  ```

### 2. Ollama + Gemma4 (Host)
```bash
# Ollama zaten yüklü, modeli çek:
ollama pull gemma4:e2b
```

### 3. Docker Servisleri (Kokoro + Parakeet + Bot)
```bash
docker compose up --build -d
```

### 4. Logları İzle
```bash
docker compose logs -f bot
```

### 5. Test
- Telegram'da bota ses gönder
- Bot sesle cevap vermeli

## Servisler

| Servis | Port | Açıklama |
|--------|------|----------|
| Kokoro TTS | 8880 | Text → Speech (GPU) |
| Parakeet STT | 5000 | Speech → Text (GPU) |
| Telegram Bot | - | Orchestrator |
| Ollama | 11434 | LLM (host, GPU) |

## Durdurma
```bash
docker compose down
```

## Notlar
- Ollama host'ta çalışır (container değil)
- `host.docker.internal` ile host'a erişir
- Kokoro ve Parakeet GPU kullanır (NVIDIA Container Toolkit gerekli)
- Parakeet ilk çalışmada model indirir (~1.2GB)
- Kokoro ilk çalışmada model indirir (~340MB)

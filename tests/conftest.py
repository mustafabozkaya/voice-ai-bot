"""Pytest config — async support + shared fixtures."""
import pytest
import sys
from pathlib import Path

# Add bot/ to sys.path so tests can `import main`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bot"))


@pytest.fixture
def isolated_cwd(tmp_path, monkeypatch):
    """Run test in an isolated temp dir so Pydantic Settings can't read real .env."""
    monkeypatch.chdir(tmp_path)
    # Clean env so tests start from a known baseline
    for key in (
        "TELEGRAM_BOT_TOKEN", "OLLAMA_URL", "KOKORO_URL", "PARAKEET_URL",
        "BOT_LANGUAGE", "OLLAMA_MODEL", "LOG_LEVEL", "TTS_VOICE", "TTS_SPEED",
        "HEALTHCHECK_HOST", "HEALTHCHECK_PORT",
    ):
        monkeypatch.delenv(key, raising=False)
    return tmp_path

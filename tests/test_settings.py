"""Tests for Settings (Pydantic config validation)."""
import pytest
from pydantic import ValidationError


def test_settings_loads_with_valid_env(isolated_cwd, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1234567890:ABC")
    from main import Settings
    s = Settings()
    assert s.telegram_bot_token == "1234567890:ABC"
    assert s.ollama_url.startswith("http")


def test_settings_requires_token(isolated_cwd):
    from main import Settings
    with pytest.raises(ValidationError):
        Settings()


def test_settings_rejects_short_token(isolated_cwd, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "short")
    from main import Settings
    with pytest.raises(ValidationError):
        Settings()


def test_settings_rejects_invalid_language(isolated_cwd, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1234567890:ABC")
    monkeypatch.setenv("BOT_LANGUAGE", "klingon")
    from main import Settings
    with pytest.raises(ValidationError):
        Settings()


def test_settings_normalizes_language_case(isolated_cwd, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1234567890:ABC")
    monkeypatch.setenv("BOT_LANGUAGE", "  EN  ")
    from main import Settings
    s = Settings()
    assert s.bot_language == "en"


def test_settings_defaults(isolated_cwd, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1234567890:ABC")
    from main import Settings
    s = Settings()
    assert s.tts_voice == "af_heart"
    assert s.max_retries == 3
    assert s.healthcheck_port == 8080
    assert s.bot_language == "tr"  # default

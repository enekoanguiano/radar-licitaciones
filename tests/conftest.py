"""Fixtures globales: bloquea llamadas reales a LLMs y define un entorno falso."""

from __future__ import annotations

import pytest
from pydantic_ai import models

# Ningún test puede llamar a un LLM real.
models.ALLOW_MODEL_REQUESTS = False

FAKE_ENV = {
    "LLM_MODEL": "anthropic:claude-sonnet-5-5",
    "ANTHROPIC_API_KEY": "sk-ant-test-0000",
    "TAVILY_API_KEY": "tvly-test-0000",
    "TELEGRAM_BOT_TOKEN": "123456:TEST-TOKEN-abcdef",
    "TELEGRAM_CHAT_ID": "-1001234567890",
}

_ALL_KEYS = [
    *FAKE_ENV,
    "GEMINI_API_KEY",
    "JINA_API_KEY",
    "DRY_RUN",
    "MIN_SCORE",
    "MAX_TENDERS",
    "HTTP_TIMEOUT",
    "MAX_RETRIES",
    "MAX_CONCURRENCY",
    "DB_PATH",
    "PROFILE_PATH",
]


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Entorno limpio con valores ficticios (sin leer el .env real)."""
    for key in _ALL_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)
    return dict(FAKE_ENV)

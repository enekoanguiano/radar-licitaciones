from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from radar.config import Settings


def load(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def test_loads_from_env_with_defaults(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Por defecto, el modelo gratuito de Gemini: el repositorio funciona recién clonado.
    monkeypatch.delenv("LLM_MODEL")
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.test-gemini-0000")
    s = load()
    assert s.llm_model == "google:gemini-3.5-flash-lite"
    assert s.dry_run is False
    assert s.min_score == 7
    assert s.max_tenders == 25
    assert s.db_path == Path("data/seen_urls.db")
    assert s.telegram_bot_token.get_secret_value() == fake_env["TELEGRAM_BOT_TOKEN"]


@pytest.mark.parametrize("missing", ["TAVILY_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"])
def test_missing_required_key_raises(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    monkeypatch.delenv(missing)
    with pytest.raises(ValidationError):
        load()


def test_missing_llm_key_for_selected_provider_raises(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(ValidationError, match="ANTHROPIC_API_KEY"):
        load()


def test_empty_env_values_are_treated_as_missing(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # En GitHub Actions un secret no definido llega como cadena vacía.
    monkeypatch.setenv("JINA_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    s = load()
    assert s.jina_api_key is None
    assert s.gemini_api_key is None
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
    with pytest.raises(ValidationError):
        load()


def test_google_provider_requires_gemini_key(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_MODEL", "google:gemini-3.8-flash")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        load()
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.test-gemini-0000")
    s = load()
    assert s.llm_provider == "google"
    assert s.llm_model_name == "gemini-3.8-flash"
    assert "AQ.test-gemini-0000" not in repr(s)


def test_unknown_provider_rejected(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for model in ("evil:model", "openai:gpt-test"):
        monkeypatch.setenv("LLM_MODEL", model)
        with pytest.raises(ValidationError, match="no soportado"):
            load()


def test_secrets_not_in_repr(fake_env: dict[str, str]) -> None:
    text = repr(load()) + str(load().model_dump())
    for secret in ("sk-ant-test-0000", "tvly-test-0000", "TEST-TOKEN-abcdef"):
        assert secret not in text


@pytest.mark.parametrize(("raw", "expected"), [("true", True), ("1", True), ("false", False)])
def test_dry_run_parses_bool(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, raw: str, expected: bool
) -> None:
    monkeypatch.setenv("DRY_RUN", raw)
    assert load().dry_run is expected


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("MIN_SCORE", "0"),
        ("MIN_SCORE", "11"),
        ("MAX_TENDERS", "0"),
        ("MAX_TENDERS", "1000"),
        ("HTTP_TIMEOUT", "0"),
        ("MAX_CONCURRENCY", "100"),
    ],
)
def test_numeric_bounds(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError):
        load()


@pytest.mark.parametrize("chat_id", ["abc", "12; DROP", ""])
def test_invalid_chat_id_rejected(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, chat_id: str
) -> None:
    monkeypatch.setenv("TELEGRAM_CHAT_ID", chat_id)
    with pytest.raises(ValidationError):
        load()


@pytest.mark.parametrize("chat_id", ["-1001234567890", "42", "@mi_canal"])
def test_valid_chat_ids(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, chat_id: str
) -> None:
    monkeypatch.setenv("TELEGRAM_CHAT_ID", chat_id)
    assert load().telegram_chat_id == chat_id

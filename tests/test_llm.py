from __future__ import annotations

import pytest
from pydantic_ai.models.anthropic import AnthropicModel

from radar.config import Settings
from radar.llm import build_model


def test_builds_anthropic_model(fake_env: dict[str, str]) -> None:
    model = build_model(Settings(_env_file=None))  # type: ignore[call-arg]
    assert isinstance(model, AnthropicModel)
    assert model.model_name == "claude-sonnet-5-5"


def test_builds_google_model(fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic_ai.models.google import GoogleModel

    monkeypatch.setenv("LLM_MODEL", "google:gemini-3.8-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.test-gemini-0000")
    model = build_model(Settings(_env_file=None))  # type: ignore[call-arg]
    assert isinstance(model, GoogleModel)
    assert model.model_name == "gemini-3.8-flash"


def test_google_retries_transient_errors() -> None:
    from radar.llm import google_retry_options

    opts = google_retry_options()
    assert opts.attempts is not None and opts.attempts >= 3
    assert opts.http_status_codes is not None
    for code in (429, 500, 503):
        assert code in opts.http_status_codes

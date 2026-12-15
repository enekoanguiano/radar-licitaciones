from __future__ import annotations

import pytest
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel

from radar.config import Settings
from radar.llm import build_model


def test_builds_anthropic_model(fake_env: dict[str, str]) -> None:
    model = build_model(Settings(_env_file=None))  # type: ignore[call-arg]
    assert isinstance(model, AnthropicModel)
    assert model.model_name == "claude-sonnet-5-5"


def test_builds_openai_model(fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "openai:gpt-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    model = build_model(Settings(_env_file=None))  # type: ignore[call-arg]
    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == "gpt-test"

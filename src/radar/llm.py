"""Construcción del modelo LLM con la API key explícita (sin depender de os.environ)."""

from __future__ import annotations

from pydantic_ai.models import Model

from radar.config import Settings


def build_model(settings: Settings) -> Model:
    name = settings.llm_model_name
    key = settings.llm_api_key
    if settings.llm_provider == "anthropic":
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        return AnthropicModel(name, provider=AnthropicProvider(api_key=key))
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    return OpenAIChatModel(name, provider=OpenAIProvider(api_key=key))

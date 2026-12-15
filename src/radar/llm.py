"""Construcción del modelo LLM con la API key explícita (sin depender de os.environ)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic_ai.models import Model

from radar.config import Settings

if TYPE_CHECKING:
    from google.genai.types import HttpRetryOptions

# Errores transitorios típicos del plan gratuito de Gemini (saturación, cuota por minuto).
_TRANSIENT_CODES = [429, 500, 502, 503, 504]


def google_retry_options() -> HttpRetryOptions:
    from google.genai.types import HttpRetryOptions

    return HttpRetryOptions(
        attempts=5,
        initial_delay=2.0,
        max_delay=30.0,
        exp_base=2.0,
        jitter=1.0,
        http_status_codes=_TRANSIENT_CODES,
    )


def build_model(settings: Settings) -> Model:
    name = settings.llm_model_name
    key = settings.llm_api_key
    if settings.llm_provider == "anthropic":
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        return AnthropicModel(name, provider=AnthropicProvider(api_key=key))
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

    return GoogleModel(
        name, provider=GoogleProvider(api_key=key, retry_options=google_retry_options())
    )

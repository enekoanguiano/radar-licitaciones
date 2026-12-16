"""Configuración estricta cargada desde variables de entorno (o .env en local)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["anthropic", "google"]
_PROVIDER_KEY_FIELD: dict[str, str] = {
    "anthropic": "anthropic_api_key",
    "google": "gemini_api_key",
}
# ID numérico (grupos/canales negativos) o @username público de canal.
_CHAT_ID_RE = re.compile(r"^(-?\d{1,20}|@[A-Za-z][A-Za-z0-9_]{4,31})$")
_MODEL_RE = re.compile(r"^[a-z0-9_-]+:[A-Za-z0-9._:/-]+$")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
        frozen=True,
        env_ignore_empty=True,  # secret vacío en CI == no definido
    )

    # --- LLM ---
    llm_model: str = "google:gemini-3.5-flash-lite"
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    # --- Fuentes ---
    tavily_api_key: SecretStr
    jina_api_key: SecretStr | None = None

    # --- Telegram ---
    telegram_bot_token: SecretStr
    telegram_chat_id: str

    # --- Comportamiento ---
    dry_run: bool = False
    min_score: int = Field(default=7, ge=1, le=10)
    max_tenders: int = Field(default=25, ge=1, le=200)
    http_timeout: float = Field(default=30.0, gt=0, le=120)
    max_retries: int = Field(default=3, ge=0, le=10)
    max_concurrency: int = Field(default=4, ge=1, le=16)
    db_path: Path = Path("data/seen_urls.db")
    # Perfil del cliente (TOML). Sin definir: consultoría de datos, software e IA.
    profile_path: Path | None = None

    @field_validator("telegram_chat_id")
    @classmethod
    def _check_chat_id(cls, v: str) -> str:
        v = v.strip()
        if not _CHAT_ID_RE.fullmatch(v):
            raise ValueError("TELEGRAM_CHAT_ID debe ser un ID numérico o @canal")
        return v

    @field_validator("llm_model")
    @classmethod
    def _check_model(cls, v: str) -> str:
        if not _MODEL_RE.fullmatch(v):
            raise ValueError("LLM_MODEL debe tener formato 'proveedor:modelo'")
        provider = v.split(":", 1)[0]
        if provider not in _PROVIDER_KEY_FIELD:
            raise ValueError(f"Proveedor LLM no soportado: {provider!r}")
        return v

    @model_validator(mode="after")
    def _check_provider_key(self) -> Settings:
        field = _PROVIDER_KEY_FIELD[self.llm_provider]
        if getattr(self, field) is None:
            raise ValueError(f"Falta {field.upper()} para LLM_MODEL={self.llm_model}")
        return self

    @property
    def llm_provider(self) -> Provider:
        return self.llm_model.split(":", 1)[0]  # type: ignore[return-value]

    @property
    def llm_model_name(self) -> str:
        return self.llm_model.split(":", 1)[1]

    @property
    def llm_api_key(self) -> SecretStr:
        key: SecretStr = getattr(self, _PROVIDER_KEY_FIELD[self.llm_provider])
        return key

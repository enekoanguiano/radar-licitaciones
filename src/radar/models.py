"""Contratos de datos entre agentes. Todo lo que cruza una frontera se valida aquí."""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

MAX_URL_LENGTH = 2048
MAX_TITLE_LENGTH = 500
IRRELEVANT_MAX_SCORE = 3

Source = Literal["placsp", "ted", "tavily"]
Requirement = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


def validate_https_url(url: str) -> str:
    """Valida forma de URL (https, host presente, sin espacios/control). No resuelve DNS."""
    url = url.strip()
    if len(url) > MAX_URL_LENGTH:
        raise ValueError("URL demasiado larga")
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise ValueError("URL con caracteres no permitidos")
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise ValueError("Solo se admiten URLs https")
    if not parts.hostname:
        raise ValueError("URL sin host")
    return url


class TenderCandidate(BaseModel):
    """Oportunidad detectada por el Scout, antes de evaluar."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str
    title: str
    source: Source
    published_at: datetime | None = None
    snippet: str = ""

    @field_validator("url")
    @classmethod
    def _url(cls, v: str) -> str:
        return validate_https_url(v)

    @field_validator("title")
    @classmethod
    def _title(cls, v: str) -> str:
        v = " ".join(v.split())
        return v[:MAX_TITLE_LENGTH] or "(sin título)"

    @field_validator("snippet")
    @classmethod
    def _snippet(cls, v: str) -> str:
        return " ".join(v.split())[:1000]


class TenderEvaluation(BaseModel):
    """Salida estructurada estricta del EvaluatorAgent."""

    model_config = ConfigDict(extra="forbid")

    es_relevante: bool
    titulo: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TITLE_LENGTH)
    ]
    presupuesto_estimado: float | None = Field(
        default=None, ge=0, description="Presupuesto base en euros sin IVA; null si no consta."
    )
    fecha_limite: str | None = Field(
        default=None,
        description="Fecha límite de presentación en formato YYYY-MM-DD; null si no consta.",
    )
    requisitos_clave: list[Requirement] = Field(default_factory=list, max_length=15)
    puntuacion_encaje: int = Field(
        ge=1, le=10, description="Encaje con desarrollo de software/IA (1-10)."
    )
    justificacion: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]

    @field_validator("fecha_limite", mode="before")
    @classmethod
    def _fecha(cls, v: object) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("fecha_limite debe ser texto YYYY-MM-DD o null")
        v = v.strip()
        if not v:
            return None
        try:
            parsed = datetime.fromisoformat(v).date() if "T" in v else date.fromisoformat(v)
            return parsed.isoformat()
        except ValueError as exc:
            raise ValueError("fecha_limite debe estar en formato YYYY-MM-DD") from exc

    @model_validator(mode="after")
    def _cap_irrelevant(self) -> TenderEvaluation:
        if not self.es_relevante and self.puntuacion_encaje > IRRELEVANT_MAX_SCORE:
            self.puntuacion_encaje = IRRELEVANT_MAX_SCORE
        return self


class EvaluatedTender(BaseModel):
    """Candidato + evaluación. La URL siempre procede del candidato, nunca del LLM."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate: TenderCandidate
    evaluation: TenderEvaluation

    @property
    def url(self) -> str:
        return self.candidate.url

    @property
    def score(self) -> int:
        return self.evaluation.puntuacion_encaje

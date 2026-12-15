from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from radar.models import EvaluatedTender, TenderCandidate, TenderEvaluation


def evaluation(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "es_relevante": True,
        "titulo": "Desarrollo de plataforma de IA para gestión documental",
        "presupuesto_estimado": 120000.0,
        "fecha_limite": "2027-01-15",
        "requisitos_clave": ["Python", "LLMs", "ENS nivel medio"],
        "puntuacion_encaje": 8,
        "justificacion": "Encaja con desarrollo de software e IA.",
    }
    base.update(overrides)
    return base


# --- TenderEvaluation -------------------------------------------------------


def test_valid_evaluation() -> None:
    ev = TenderEvaluation.model_validate(evaluation())
    assert ev.puntuacion_encaje == 8
    assert ev.fecha_limite == "2027-01-15"


@pytest.mark.parametrize("score", [0, 11, -3])
def test_evaluation_rejects_out_of_range_score(score: int) -> None:
    with pytest.raises(ValidationError):
        TenderEvaluation.model_validate(evaluation(puntuacion_encaje=score))


def test_evaluation_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        TenderEvaluation.model_validate(evaluation(url="https://evil.example"))


def test_negative_budget_rejected() -> None:
    with pytest.raises(ValidationError):
        TenderEvaluation.model_validate(evaluation(presupuesto_estimado=-1))


def test_nullable_fields_accept_none() -> None:
    ev = TenderEvaluation.model_validate(evaluation(presupuesto_estimado=None, fecha_limite=None))
    assert ev.presupuesto_estimado is None
    assert ev.fecha_limite is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("2027-01-15", "2027-01-15"), ("2027-01-15T14:00:00", "2027-01-15"), ("  ", None)],
)
def test_fecha_limite_normalized_to_iso_date(raw: str, expected: str | None) -> None:
    assert TenderEvaluation.model_validate(evaluation(fecha_limite=raw)).fecha_limite == expected


@pytest.mark.parametrize("raw", ["15/01/2027", "mañana", "2027-13-45"])
def test_fecha_limite_rejects_non_iso(raw: str) -> None:
    with pytest.raises(ValidationError):
        TenderEvaluation.model_validate(evaluation(fecha_limite=raw))


def test_irrelevant_tender_score_is_capped() -> None:
    ev = TenderEvaluation.model_validate(evaluation(es_relevante=False, puntuacion_encaje=9))
    assert ev.puntuacion_encaje <= 3


def test_requirements_list_is_bounded() -> None:
    with pytest.raises(ValidationError):
        TenderEvaluation.model_validate(evaluation(requisitos_clave=["x"] * 50))


def test_empty_title_rejected() -> None:
    with pytest.raises(ValidationError):
        TenderEvaluation.model_validate(evaluation(titulo=""))


# --- TenderCandidate --------------------------------------------------------


def test_candidate_valid() -> None:
    c = TenderCandidate(
        url="https://contrataciondelestado.es/wps/poc?uri=deeplink:detalle_licitacion&idEvl=abc",
        title="Servicio de desarrollo",
        source="placsp",
        published_at=datetime(2026, 12, 14, tzinfo=UTC),
    )
    assert c.url.startswith("https://")


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/tender",
        "ftp://example.com/x",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://",
    ],
)
def test_candidate_rejects_non_https(url: str) -> None:
    with pytest.raises(ValidationError):
        TenderCandidate(url=url, title="t", source="tavily")


def test_candidate_rejects_overlong_url() -> None:
    with pytest.raises(ValidationError):
        TenderCandidate(url="https://example.com/" + "a" * 3000, title="t", source="tavily")


def test_candidate_title_is_stripped_and_truncated() -> None:
    c = TenderCandidate(url="https://example.com/x", title="  " + "a" * 1000 + "  ", source="ted")
    assert len(c.title) <= 500
    assert not c.title.startswith(" ")


def test_evaluated_tender_combines_both() -> None:
    c = TenderCandidate(url="https://example.com/x", title="t", source="ted")
    et = EvaluatedTender(candidate=c, evaluation=TenderEvaluation.model_validate(evaluation()))
    assert et.url == "https://example.com/x"
    assert et.score == 8

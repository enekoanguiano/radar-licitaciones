from __future__ import annotations

import json
from datetime import date
from typing import Any

import httpx
import pytest
import respx
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from radar.agents.briefing import (
    BriefingOutcome,
    build_briefing_agent,
    render_briefing,
    run_briefing,
    select_for_briefing,
)
from radar.config import Settings
from radar.models import EvaluatedTender, TenderCandidate, TenderEvaluation
from radar.tools import TelegramError, ToolDeps

TG_URL = "https://api.telegram.org/bot123456:TEST-TOKEN-abcdef/sendMessage"
TODAY = date(2026, 12, 15)


async def no_sleep(_: float) -> None:
    return None


def tender(n: int, score: int, **ev: Any) -> EvaluatedTender:
    evaluation = {
        "es_relevante": True,
        "titulo": f"Plataforma IA #{n} (fase 2.0)",
        "presupuesto_estimado": 120000.5,
        "fecha_limite": "2027-01-15",
        "requisitos_clave": ["Python", "ENS-medio"],
        "puntuacion_encaje": score,
        "justificacion": f"Justificación {n}.",
    }
    evaluation.update(ev)
    return EvaluatedTender(
        candidate=TenderCandidate(
            url=f"https://contrataciondelestado.es/d/{n}_(x)", title=f"T{n}", source="placsp"
        ),
        evaluation=TenderEvaluation.model_validate(evaluation),
    )


@pytest.fixture
async def tool_deps(fake_env: dict[str, str]):  # type: ignore[no-untyped-def]
    async with httpx.AsyncClient() as client:
        yield ToolDeps(
            client=client,
            settings=Settings(_env_file=None, max_retries=0),  # type: ignore[call-arg]
            sleep=no_sleep,
        )


@pytest.fixture
def telegram(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(TG_URL).respond(200, json={"ok": True})


def sent_texts(route: respx.Route) -> list[str]:
    return [json.loads(c.request.content)["text"] for c in route.calls]


def scripted(*turns: list[ToolCallPart] | str) -> FunctionModel:
    queue = list(turns)

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turn = queue.pop(0) if queue else "Hecho."
        if isinstance(turn, str):
            return ModelResponse(parts=[TextPart(turn)])
        return ModelResponse(parts=list(turn))

    return FunctionModel(fn)


def send_call(intro: str = "Hoy hay oportunidades.", resumenes: Any = None) -> ToolCallPart:
    return ToolCallPart(
        "send_telegram_message",
        {"introduccion": intro, "resumenes": resumenes if resumenes is not None else []},
    )


# --- selección y renderizado (deterministas) -----------------------------------


def test_select_filters_below_min_score_and_sorts() -> None:
    selected = select_for_briefing([tender(1, 6), tender(2, 9), tender(3, 7)], min_score=7)
    assert [t.score for t in selected] == [9, 7]


def test_render_escapes_all_dynamic_text() -> None:
    text = render_briefing(
        [tender(1, 8)],
        intro="Ojo: 2 *nuevas*!",
        summaries={1: "Usa [link](https://evil.x)"},
        today=TODAY,
    )
    assert "Plataforma IA \\#1 \\(fase 2\\.0\\)" in text
    assert "Ojo: 2 \\*nuevas\\*\\!" in text
    assert "evil" not in text  # el LLM no puede crear enlaces
    assert "(https://contrataciondelestado.es/d/1_(x\\))" in text  # URL desde la BD
    assert "120\\.000 €" in text
    assert "2027\\-01\\-15" in text
    assert "8/10" in text


def test_render_handles_missing_budget_and_deadline() -> None:
    text = render_briefing(
        [tender(1, 8, presupuesto_estimado=None, fecha_limite=None)],
        intro="",
        summaries={},
        today=TODAY,
    )
    assert "no consta" in text
    assert "Justificación 1\\." in text  # sin resumen del LLM -> justificación


# --- agente con tool protegida --------------------------------------------------


async def test_agent_sends_via_tool(tool_deps: ToolDeps, telegram: respx.Route) -> None:
    agent = build_briefing_agent(
        scripted([send_call(resumenes=[{"ref": 1, "resumen": "Muy alineada."}])], "Enviado.")
    )
    outcome = await run_briefing(agent, tool_deps, [tender(1, 9)], evaluated_count=3, today=TODAY)
    assert outcome.messages == 1
    assert outcome.sent_urls == ["https://contrataciondelestado.es/d/1_(x)"]
    text = sent_texts(telegram)[0]
    assert "Muy alineada\\." in text
    assert "Hoy hay oportunidades\\." in text


async def test_tool_rejects_unknown_ref(tool_deps: ToolDeps, telegram: respx.Route) -> None:
    agent = build_briefing_agent(
        scripted(
            [send_call(resumenes=[{"ref": 99, "resumen": "inventada"}])],
            [send_call(resumenes=[{"ref": 1, "resumen": "buena"}])],
            "Ok",
        )
    )
    await run_briefing(agent, tool_deps, [tender(1, 9)], evaluated_count=1, today=TODAY)
    assert telegram.call_count == 1
    assert "inventada" not in sent_texts(telegram)[0]


async def test_tool_sends_only_once(tool_deps: ToolDeps, telegram: respx.Route) -> None:
    agent = build_briefing_agent(scripted([send_call()], [send_call()], "Ok"))
    await run_briefing(agent, tool_deps, [tender(1, 9)], evaluated_count=1, today=TODAY)
    assert telegram.call_count == 1


async def test_fallback_when_agent_never_sends(tool_deps: ToolDeps, telegram: respx.Route) -> None:
    agent = build_briefing_agent(TestModel(call_tools=[]))
    outcome = await run_briefing(agent, tool_deps, [tender(1, 9)], evaluated_count=1, today=TODAY)
    assert telegram.call_count == 1
    assert outcome.sent_urls
    assert "Justificación 1\\." in sent_texts(telegram)[0]


async def test_fallback_when_llm_crashes(tool_deps: ToolDeps, telegram: respx.Route) -> None:
    def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError("caído")

    outcome = await run_briefing(
        build_briefing_agent(FunctionModel(broken)),
        tool_deps,
        [tender(1, 9)],
        evaluated_count=1,
        today=TODAY,
    )
    assert outcome.messages == 1


async def test_no_relevant_tenders_sends_notice_without_llm(
    tool_deps: ToolDeps, telegram: respx.Route
) -> None:
    def must_not_run(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("no debe llamarse al LLM")

    outcome = await run_briefing(
        build_briefing_agent(FunctionModel(must_not_run)),
        tool_deps,
        [],
        evaluated_count=5,
        today=TODAY,
    )
    assert outcome == BriefingOutcome(sent_urls=[], messages=1)
    assert "Sin licitaciones" in sent_texts(telegram)[0]


async def test_dry_run_no_send(tool_deps: ToolDeps, respx_mock: respx.MockRouter) -> None:
    deps = ToolDeps(
        client=tool_deps.client,
        settings=tool_deps.settings.model_copy(update={"dry_run": True}),
        sleep=no_sleep,
    )
    agent = build_briefing_agent(scripted([send_call()], "Ok"))
    outcome = await run_briefing(agent, deps, [tender(1, 9)], evaluated_count=1, today=TODAY)
    assert outcome.messages == 0
    assert outcome.sent_urls == []
    assert not respx_mock.calls


async def test_telegram_failure_propagates(
    tool_deps: ToolDeps, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(TG_URL).respond(403, json={"ok": False, "description": "Forbidden"})
    agent = build_briefing_agent(scripted([send_call()], "Ok"))
    with pytest.raises(TelegramError):
        await run_briefing(agent, tool_deps, [tender(1, 9)], evaluated_count=1, today=TODAY)


def test_render_neutralizes_autolinks_and_shows_domain() -> None:
    t = tender(1, 8, titulo="Oferta en evil.com", justificacion="Escribe a @spammer ya.")
    text = render_briefing([t], intro="Mira www.phish.org", summaries={}, today=TODAY)
    for bad in ("evil", "@spammer", "phish"):
        assert bad not in text
    assert "[Ver en contrataciondelestado\\.es](" in text


async def test_slow_llm_times_out_and_falls_back(
    tool_deps: ToolDeps, telegram: respx.Route, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    import radar.agents.briefing as br_mod

    monkeypatch.setattr(br_mod, "LLM_TIMEOUT", 0.05)

    async def hangs(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await asyncio.sleep(10)
        raise AssertionError("no debería llegar aquí")

    outcome = await run_briefing(
        build_briefing_agent(FunctionModel(hangs)),
        tool_deps,
        [tender(1, 9)],
        evaluated_count=1,
        today=TODAY,
    )
    assert outcome.messages == 1  # resumen determinista enviado igualmente

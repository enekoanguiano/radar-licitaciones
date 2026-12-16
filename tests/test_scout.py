from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from radar.agents.scout import (
    MAX_WEB_SEARCHES,
    ScoutDeps,
    build_scout_agent,
    is_relevant,
    run_scout,
)
from radar.config import Settings
from radar.models import TenderCandidate
from radar.profile import DEFAULT_PROFILE
from radar.storage import SeenStore
from radar.tools import TAVILY_URL, FeedSpec, ToolDeps

FIXTURES = Path(__file__).parent / "fixtures"
FEED_URL = "https://contrataciondelestado.es/sindicacion/fixture.atom"
FEEDS = (FeedSpec("placsp", FEED_URL),)
SINCE = datetime(2026, 12, 14, 7, 0, tzinfo=UTC)
TAVILY_HIT = {
    "title": "Licitación plataforma inteligencia artificial",
    "url": "https://www.boe.es/anuncio/ia-1",
    "content": "Contrato de desarrollo de software con IA",
}


async def no_sleep(_: float) -> None:
    return None


@pytest.fixture
async def tool_deps(fake_env: dict[str, str]):  # type: ignore[no-untyped-def]
    async with httpx.AsyncClient() as client:
        yield ToolDeps(client=client, settings=Settings(_env_file=None), sleep=no_sleep)  # type: ignore[call-arg]


@pytest.fixture
def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    with SeenStore(tmp_path / "seen.db") as s:
        yield s


@pytest.fixture
def mocked_sources(respx_mock: respx.MockRouter) -> respx.MockRouter:
    respx_mock.get(FEED_URL).respond(200, content=(FIXTURES / "placsp_sample.atom").read_bytes())
    respx_mock.post(TAVILY_URL).respond(200, json={"results": [TAVILY_HIT]})
    return respx_mock


def scripted_model(*tool_calls: ToolCallPart) -> FunctionModel:
    """Modelo que primero emite `tool_calls` y luego termina con un ScoutReport."""
    state = {"turn": 0}

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        state["turn"] += 1
        if state["turn"] == 1:
            return ModelResponse(parts=list(tool_calls))
        out = info.output_tools[0]
        return ModelResponse(
            parts=[ToolCallPart(out.name, {"consultas_realizadas": [], "notas": "ok"})]
        )

    return FunctionModel(fn)


# --- prefiltro ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Servicio de desarrollo de software",
        "Plataforma de INTELIGENCIA ARTIFICIAL",
        "Implantación de un sistema de información",
        "Aplicación móvil y portal web",
        "Modelo de IA generativa para atención ciudadana",
        "Sistema de gestión documental electrónica",
        "Plataforma de gestión de expedientes en la nube",
        "Desarrollo de un sistema informático de citas",
        "Servicios de programación (CPV 72212000)",
        "Nueva app municipal",
    ],
)
def test_prefilter_accepts_software(text: str) -> None:
    assert is_relevant(text)


@pytest.mark.parametrize(
    "text",
    [
        "Suministro de mobiliario de oficina",
        "Obras de urbanización",
        "Vía pública",
        "Sistema de gestión de residuos urbanos",
        "Implantación de un sistema de gestión de calidad ISO 9001",
        "Plataforma de gestión de la flota de autobuses",
        "Desarrollo de sistemas de riego",
        "Renovación de licencias Microsoft (CPV 48000000)",
        "Suministro de aparatos de climatización",
    ],
)
def test_prefilter_rejects_unrelated(text: str) -> None:
    assert not is_relevant(text)


# --- agente --------------------------------------------------------------------


async def test_agent_tools_collect_candidates(
    tool_deps: ToolDeps, mocked_sources: respx.MockRouter
) -> None:
    deps = ScoutDeps(tools=tool_deps, since=SINCE, feeds=FEEDS)
    agent = build_scout_agent(TestModel(call_tools="all"))
    await agent.run("Busca licitaciones", deps=deps)
    urls = {c.url for c in deps.collected}
    assert TAVILY_HIT["url"] in urls
    assert any("AAA111" in u for u in urls)
    # La búsqueda web se limita a los portales de contratación del perfil.
    tavily = [c for c in mocked_sources.calls if str(c.request.url) == TAVILY_URL]
    body = json.loads(tavily[-1].request.content)
    assert body["include_domains"] == list(DEFAULT_PROFILE.dominios)


async def test_web_search_calls_are_capped(
    tool_deps: ToolDeps, mocked_sources: respx.MockRouter
) -> None:
    calls = [ToolCallPart("buscar_web", {"query": f"q{i}"}) for i in range(MAX_WEB_SEARCHES + 4)]
    deps = ScoutDeps(tools=tool_deps, since=SINCE, feeds=FEEDS)
    await build_scout_agent(scripted_model(*calls)).run("x", deps=deps)
    assert mocked_sources.routes[1].call_count == MAX_WEB_SEARCHES


# --- run_scout (orquestación determinista) --------------------------------------


async def test_run_scout_returns_new_relevant_urls(
    tool_deps: ToolDeps, store: SeenStore, mocked_sources: respx.MockRouter
) -> None:
    agent = build_scout_agent(TestModel(call_tools="all"))
    result = await run_scout(
        agent=agent, tool_deps=tool_deps, store=store, since=SINCE, max_tenders=10, feeds=FEEDS
    )
    titles = [c.title for c in result]
    assert any("desarrollo de software" in t for t in titles)
    assert not any("mobiliario" in t for t in titles)  # prefiltro
    assert not any("antigua" in t for t in titles)  # > 24h
    assert len({c.url for c in result}) == len(result)
    assert result[0].source == "placsp"  # fuentes oficiales primero


async def test_run_scout_keeps_vague_title_with_it_cpv(
    tool_deps: ToolDeps, store: SeenStore, respx_mock: respx.MockRouter
) -> None:
    respx_mock.get(FEED_URL).respond(200, content=(FIXTURES / "placsp_codice.atom").read_bytes())
    respx_mock.post(TAVILY_URL).respond(200, json={"results": []})
    agent = build_scout_agent(TestModel(call_tools="all"))
    result = await run_scout(
        agent=agent, tool_deps=tool_deps, store=store, since=SINCE, max_tenders=10, feeds=FEEDS
    )
    titles = [c.title for c in result]
    assert titles == ["Servicio de soporte para la gestión municipal"]  # solo pasa por CPV 72


async def test_run_scout_excludes_seen(
    tool_deps: ToolDeps, store: SeenStore, mocked_sources: respx.MockRouter
) -> None:
    seen = TenderCandidate(url=TAVILY_HIT["url"], title="x", source="tavily")
    store.mark_pending([seen])
    store.mark_evaluated(seen.url, score=4)
    result = await run_scout(
        agent=build_scout_agent(TestModel(call_tools="all")),
        tool_deps=tool_deps,
        store=store,
        since=SINCE,
        max_tenders=10,
        feeds=FEEDS,
    )
    assert TAVILY_HIT["url"] not in {c.url for c in result}


async def test_run_scout_caps_results(
    tool_deps: ToolDeps, store: SeenStore, mocked_sources: respx.MockRouter
) -> None:
    result = await run_scout(
        agent=build_scout_agent(TestModel(call_tools="all")),
        tool_deps=tool_deps,
        store=store,
        since=SINCE,
        max_tenders=1,
        feeds=FEEDS,
    )
    assert len(result) == 1


async def test_run_scout_falls_back_when_llm_fails(
    tool_deps: ToolDeps, store: SeenStore, mocked_sources: respx.MockRouter
) -> None:
    def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError("LLM caído")

    result = await run_scout(
        agent=build_scout_agent(FunctionModel(broken)),
        tool_deps=tool_deps,
        store=store,
        since=SINCE,
        max_tenders=10,
        feeds=FEEDS,
    )
    urls = {c.url for c in result}
    assert TAVILY_HIT["url"] in urls  # búsquedas por defecto
    assert any("AAA111" in u for u in urls)  # feeds oficiales


async def test_run_scout_survives_all_sources_down(
    tool_deps: ToolDeps, store: SeenStore, respx_mock: respx.MockRouter
) -> None:
    respx_mock.get(FEED_URL).respond(503)
    respx_mock.post(TAVILY_URL).respond(503)
    result = await run_scout(
        agent=build_scout_agent(TestModel(call_tools="all")),
        tool_deps=tool_deps,
        store=store,
        since=SINCE,
        max_tenders=10,
        feeds=FEEDS,
    )
    assert result == []


async def test_run_scout_times_out_slow_llm_and_falls_back(
    tool_deps: ToolDeps,
    store: SeenStore,
    mocked_sources: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    import radar.agents.scout as scout_mod

    monkeypatch.setattr(scout_mod, "LLM_TIMEOUT", 0.05)

    async def hangs(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await asyncio.sleep(10)
        raise AssertionError("no debería llegar aquí")

    result = await run_scout(
        agent=build_scout_agent(FunctionModel(hangs)),
        tool_deps=tool_deps,
        store=store,
        since=SINCE,
        max_tenders=10,
        feeds=FEEDS,
    )
    assert any("AAA111" in c.url for c in result)  # degradó a modo determinista

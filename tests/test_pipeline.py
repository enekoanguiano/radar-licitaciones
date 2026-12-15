from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from radar.__main__ import main
from radar.config import Settings
from radar.pipeline import PipelineDeps, lookback_since, run_pipeline
from radar.storage import SeenStore, Status
from radar.tools import JINA_BASE, TAVILY_URL, FeedSpec, TelegramError, ToolDeps

FIXTURES = Path(__file__).parent / "fixtures"
FEED_URL = "https://contrataciondelestado.es/sindicacion/fixture.atom"
TG_URL = "https://api.telegram.org/bot123456:TEST-TOKEN-abcdef/sendMessage"
NOW = datetime(2026, 12, 15, 7, 0, tzinfo=UTC)  # martes
SOFTWARE_URL = (
    "https://contrataciondelestado.es/wps/poc?uri=deeplink:detalle_licitacion&idEvl=AAA111"
)
GOOD: dict[str, Any] = {
    "es_relevante": True,
    "titulo": "Servicio de desarrollo de software e IA",
    "presupuesto_estimado": 150000.0,
    "fecha_limite": "2027-01-20",
    "requisitos_clave": ["Python"],
    "puntuacion_encaje": 9,
    "justificacion": "Encaje directo.",
}


async def public_resolver(host: str) -> list[str]:
    return ["93.184.216.34"]


async def no_sleep(_: float) -> None:
    return None


def briefing_model() -> FunctionModel:
    state = {"turn": 0}

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        state["turn"] += 1
        if state["turn"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "send_telegram_message",
                        {"introduccion": "Una oportunidad clara.", "resumenes": []},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("Enviado")])

    return FunctionModel(fn)


@pytest.fixture
def sources(respx_mock: respx.MockRouter) -> respx.MockRouter:
    respx_mock.get(FEED_URL).respond(200, content=(FIXTURES / "placsp_sample.atom").read_bytes())
    respx_mock.post(TAVILY_URL).respond(200, json={"results": []})
    respx_mock.get(url__startswith=JINA_BASE).respond(200, text="Pliego " * 100)
    return respx_mock


def make_deps(
    client: httpx.AsyncClient, store: SeenStore, *, dry_run: bool = False
) -> PipelineDeps:
    settings = Settings(_env_file=None, dry_run=dry_run, max_retries=0)  # type: ignore[call-arg]
    return PipelineDeps(
        settings=settings,
        tools=ToolDeps(client=client, settings=settings, resolver=public_resolver, sleep=no_sleep),
        store=store,
        scout_model=TestModel(call_tools="all"),
        evaluator_model=TestModel(custom_output_args=GOOD),
        briefing_model=briefing_model(),
        feeds=(FeedSpec("placsp", FEED_URL),),
        now=lambda: NOW,
    )


# --- ventana temporal ---------------------------------------------------------


@pytest.mark.parametrize(
    ("now", "hours"),
    [
        (datetime(2026, 12, 15, 7, tzinfo=UTC), 24),  # martes
        (datetime(2026, 12, 14, 7, tzinfo=UTC), 72),  # lunes: cubre el fin de semana
    ],
)
def test_lookback_since(now: datetime, hours: int) -> None:
    assert lookback_since(now) == now - timedelta(hours=hours)


# --- pipeline --------------------------------------------------------------------


async def test_pipeline_end_to_end(
    fake_env: dict[str, str], tmp_path: Path, sources: respx.MockRouter
) -> None:
    tg = sources.post(TG_URL).respond(200, json={"ok": True})
    async with httpx.AsyncClient() as client:
        with SeenStore(tmp_path / "seen.db") as store:
            report = await run_pipeline(make_deps(client, store))
            assert store.status_of(SOFTWARE_URL) is Status.NOTIFIED
    assert report.candidates >= 1
    assert report.selected >= 1
    assert report.messages == 1
    text = json.loads(tg.calls.last.request.content)["text"]
    assert "Una oportunidad clara\\." in text


async def test_second_run_does_not_renotify(
    fake_env: dict[str, str], tmp_path: Path, sources: respx.MockRouter
) -> None:
    tg = sources.post(TG_URL).respond(200, json={"ok": True})
    async with httpx.AsyncClient() as client:
        with SeenStore(tmp_path / "seen.db") as store:
            await run_pipeline(make_deps(client, store))
            report = await run_pipeline(make_deps(client, store))
    assert report.candidates == 0
    assert "Sin licitaciones" in json.loads(tg.calls.last.request.content)["text"]


async def test_dry_run_no_db_no_telegram(
    fake_env: dict[str, str], tmp_path: Path, sources: respx.MockRouter
) -> None:
    db = tmp_path / "seen.db"
    async with httpx.AsyncClient() as client:
        with SeenStore(db, readonly=True) as store:
            report = await run_pipeline(make_deps(client, store, dry_run=True))
    assert report.messages == 0
    assert report.briefing_text  # se puede imprimir para revisión
    assert not any(c.request.url.host == "api.telegram.org" for c in sources.calls)
    assert not db.exists()


async def test_telegram_failure_requeues_selected(
    fake_env: dict[str, str], tmp_path: Path, sources: respx.MockRouter
) -> None:
    sources.post(TG_URL).respond(500)
    async with httpx.AsyncClient() as client:
        with SeenStore(tmp_path / "seen.db") as store:
            with pytest.raises(TelegramError):
                await run_pipeline(make_deps(client, store))
            assert store.status_of(SOFTWARE_URL) is Status.PENDING


# --- CLI ----------------------------------------------------------------------


def test_cli_config_error_exits_2_without_leaking(
    fake_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("TELEGRAM_CHAT_ID")
    monkeypatch.chdir(Path(__file__).parent)  # sin .env real
    assert main(["--dry-run"]) == 2
    out = capsys.readouterr()
    combined = out.out + out.err
    assert "TELEGRAM_CHAT_ID" in combined.upper()
    for secret in ("sk-ant-test-0000", "tvly-test-0000", "TEST-TOKEN"):
        assert secret not in combined

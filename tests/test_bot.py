from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from radar.bot import MAX_ON_DEMAND, RadarBot, run_radar_now
from radar.config import Settings
from radar.pipeline import RunReport
from radar.tools import ToolDeps

TOKEN = "123456:TEST-TOKEN-abcdef"
SEND_URL = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
UPDATES_URL = f"https://api.telegram.org/bot{TOKEN}/getUpdates"
CHAT_ID = -1001234567890  # el de fake_env
NOW = datetime(2026, 12, 15, 9, 30, tzinfo=UTC)


async def no_sleep(_: float) -> None:
    return None


def report(**kw: Any) -> RunReport:
    base: dict[str, Any] = {
        "candidates": 10,
        "evaluated": 10,
        "selected": 2,
        "messages": 1,
        "dry_run": False,
    }
    return RunReport(**{**base, **kw})


class FakeRunner:
    def __init__(self, result: RunReport | Exception | None = None) -> None:
        self.calls: list[int] = []
        self.result = result or report()
        self.release = asyncio.Event()
        self.release.set()

    async def __call__(self, n: int) -> RunReport:
        self.calls.append(n)
        await self.release.wait()
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def msg(text: str, chat_id: int = CHAT_ID, update_id: int = 1) -> dict[str, Any]:
    return {"update_id": update_id, "message": {"chat": {"id": chat_id}, "text": text}}


def sent_texts(route: respx.Route) -> list[str]:
    return [json.loads(c.request.content)["text"] for c in route.calls]


@pytest.fixture
async def tools(fake_env: dict[str, str]) -> AsyncIterator[ToolDeps]:
    async with httpx.AsyncClient() as client:
        yield ToolDeps(
            client=client,
            settings=Settings(_env_file=None, max_retries=0),  # type: ignore[call-arg]
            sleep=no_sleep,
        )


@pytest.fixture
def send(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(SEND_URL).respond(200, json={"ok": True})


def make_bot(tools: ToolDeps, runner: FakeRunner | None = None) -> RadarBot:
    return RadarBot(
        tools=tools,
        runner=runner or FakeRunner(),
        counts=lambda: {"notified": 3, "evaluated": 5, "pending": 1},
        now=lambda: NOW,
    )


async def finish(bot: RadarBot) -> None:
    if bot.task is not None:
        await bot.task


# --- comandos -------------------------------------------------------------------


async def test_help_lists_commands(tools: ToolDeps, send: respx.Route) -> None:
    await make_bot(tools).handle(msg("/ayuda"))
    (text,) = sent_texts(send)
    assert "/radar" in text and "/estado" in text


async def test_start_also_shows_help(tools: ToolDeps, send: respx.Route) -> None:
    await make_bot(tools).handle(msg("/start"))
    assert "/radar" in sent_texts(send)[0]


async def test_ignores_other_chats(tools: ToolDeps, send: respx.Route) -> None:
    runner = FakeRunner()
    bot = make_bot(tools, runner)
    await bot.handle(msg("/radar", chat_id=999))
    await finish(bot)
    assert not send.called
    assert runner.calls == []


async def test_ignores_plain_text_and_non_messages(tools: ToolDeps, send: respx.Route) -> None:
    bot = make_bot(tools)
    await bot.handle(msg("hola"))
    await bot.handle({"update_id": 2, "edited_message": {"chat": {"id": CHAT_ID}}})
    assert not send.called


async def test_unknown_command(tools: ToolDeps, send: respx.Route) -> None:
    await make_bot(tools).handle(msg("/borrar_todo"))
    assert "/ayuda" in sent_texts(send)[0]


async def test_radar_runs_and_reports(tools: ToolDeps, send: respx.Route) -> None:
    runner = FakeRunner(report(evaluated=7, selected=2))
    bot = make_bot(tools, runner)
    await bot.handle(msg("/radar"))
    await finish(bot)
    assert runner.calls == [min(tools.settings.max_tenders, MAX_ON_DEMAND)]
    first, last = sent_texts(send)
    assert "Buscando" in first
    assert "7" in last and "2" in last


async def test_radar_accepts_count_and_bot_suffix(tools: ToolDeps, send: respx.Route) -> None:
    runner = FakeRunner()
    bot = make_bot(tools, runner)
    await bot.handle(msg("/radar@MiRadarBot 3"))
    await finish(bot)
    assert runner.calls == [3]


async def test_radar_count_is_capped(tools: ToolDeps, send: respx.Route) -> None:
    runner = FakeRunner()
    bot = make_bot(tools, runner)
    await bot.handle(msg("/radar 9999"))
    await finish(bot)
    assert runner.calls == [MAX_ON_DEMAND]


@pytest.mark.parametrize("arg", ["abc", "0", "-3", "1 2", "٣"])
async def test_radar_rejects_bad_argument(tools: ToolDeps, send: respx.Route, arg: str) -> None:
    runner = FakeRunner()
    bot = make_bot(tools, runner)
    await bot.handle(msg(f"/radar {arg}"))
    await finish(bot)
    assert runner.calls == []
    assert "Uso" in sent_texts(send)[0]


async def test_only_one_search_at_a_time(tools: ToolDeps, send: respx.Route) -> None:
    runner = FakeRunner()
    runner.release.clear()
    bot = make_bot(tools, runner)
    await bot.handle(msg("/radar"))
    await bot.handle(msg("/radar", update_id=2))
    assert "en curso" in sent_texts(send)[-1]
    runner.release.set()
    await finish(bot)
    assert len(runner.calls) == 1


async def test_failure_is_reported_without_details(tools: ToolDeps, send: respx.Route) -> None:
    runner = FakeRunner(RuntimeError("detalle interno sk-secreto"))
    bot = make_bot(tools, runner)
    await bot.handle(msg("/radar"))
    await finish(bot)
    last = sent_texts(send)[-1]
    assert "RuntimeError" in last
    assert "sk-secreto" not in last


async def test_status_shows_db_counts_and_last_run(tools: ToolDeps, send: respx.Route) -> None:
    bot = make_bot(tools, FakeRunner(report(evaluated=4, selected=1)))
    await bot.handle(msg("/estado"))
    before = sent_texts(send)[-1]
    assert "3" in before and "5" in before  # notificadas / evaluadas
    assert "ninguna" in before.lower()

    await bot.handle(msg("/radar", update_id=2))
    await finish(bot)
    await bot.handle(msg("/estado", update_id=3))
    after = sent_texts(send)[-1]
    assert "4" in after


# --- sondeo de Telegram -----------------------------------------------------------


async def test_poll_once_handles_updates_and_advances_offset(
    tools: ToolDeps, send: respx.Route, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(UPDATES_URL).respond(
        200, json={"ok": True, "result": [msg("/ayuda", update_id=5), msg("hola", update_id=6)]}
    )
    bot = make_bot(tools)
    await bot.poll_once(poll_seconds=0)
    assert bot.offset == 7
    assert send.call_count == 1

    await bot.poll_once(poll_seconds=0)
    assert json.loads(route.calls[-1].request.content)["offset"] == 7


async def test_skip_backlog_ignores_old_commands(
    tools: ToolDeps, send: respx.Route, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(UPDATES_URL).respond(
        200, json={"ok": True, "result": [msg("/radar", update_id=41)]}
    )
    runner = FakeRunner()
    bot = make_bot(tools, runner)
    await bot.skip_backlog()
    assert bot.offset == 42
    assert runner.calls == []
    assert not send.called


async def test_bad_update_does_not_stop_the_bot(
    tools: ToolDeps, send: respx.Route, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(UPDATES_URL).respond(
        200,
        json={
            "ok": True,
            "result": [{"update_id": 8, "message": "basura"}, msg("/ayuda", update_id=9)],
        },
    )
    bot = make_bot(tools)
    await bot.poll_once(poll_seconds=0)
    assert bot.offset == 10
    assert send.call_count == 1


# --- ejecución real bajo demanda ----------------------------------------------------


async def test_on_demand_run_sends_but_never_writes_db(
    fake_env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import radar.bot as bot_mod

    seen: dict[str, Any] = {}

    async def fake_pipeline(deps: Any) -> RunReport:
        seen["readonly"] = deps.store.readonly
        seen["dry_run"] = deps.settings.dry_run
        seen["max"] = deps.settings.max_tenders
        return report()

    monkeypatch.setattr(bot_mod, "run_pipeline", fake_pipeline)
    settings = Settings(_env_file=None, dry_run=True, db_path=tmp_path / "x.db")  # type: ignore[call-arg]
    async with httpx.AsyncClient() as client:
        await run_radar_now(settings, client, "test", max_tenders=4)
    assert seen == {"readonly": True, "dry_run": False, "max": 4}
    assert not (tmp_path / "x.db").exists()

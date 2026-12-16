from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx

from radar.config import Settings
from radar.security import UnsafeURLError
from radar.tools import (
    JINA_BASE,
    TAVILY_URL,
    FeedSpec,
    TelegramError,
    ToolDeps,
    fetch_rss,
    read_with_jina,
    search_tavily,
    send_telegram_message,
)

FIXTURES = Path(__file__).parent / "fixtures"
FEED_URL = "https://contrataciondelestado.es/sindicacion/fixture.atom"
TG_URL = "https://api.telegram.org/bot123456:TEST-TOKEN-abcdef/sendMessage"


async def public_resolver(host: str) -> list[str]:
    return ["93.184.216.34"]


async def no_sleep(_: float) -> None:
    return None


@pytest.fixture
async def deps(fake_env: dict[str, str]):  # type: ignore[no-untyped-def]
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    async with httpx.AsyncClient() as client:
        yield ToolDeps(client=client, settings=settings, resolver=public_resolver, sleep=no_sleep)


def with_settings(deps: ToolDeps, **changes: object) -> ToolDeps:
    return ToolDeps(
        client=deps.client,
        settings=deps.settings.model_copy(update=changes),
        resolver=deps.resolver,
        sleep=deps.sleep,
    )


# --- Tavily ------------------------------------------------------------------


async def test_tavily_parses_results(deps: ToolDeps, respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(TAVILY_URL).respond(
        200,
        json={
            "results": [
                {"title": "Licitación IA", "url": "https://boe.es/x", "content": "desarrollo"},
                {"title": "Inseguro", "url": "http://bad.example/y", "content": ""},
            ]
        },
    )
    results = await search_tavily(deps, "licitación desarrollo software")
    assert [r.url for r in results] == ["https://boe.es/x"]
    assert results[0].source == "tavily"
    req = route.calls.last.request
    assert req.headers["Authorization"] == "Bearer tvly-test-0000"
    body = json.loads(req.content)
    assert body["time_range"] == "day"
    assert "api_key" not in body


async def test_tavily_time_range_is_configurable(
    deps: ToolDeps, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(TAVILY_URL).respond(200, json={"results": []})
    await search_tavily(deps, "q", time_range="week")
    assert json.loads(route.calls.last.request.content)["time_range"] == "week"


async def test_tavily_retries_on_429(deps: ToolDeps, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(TAVILY_URL).side_effect = [
        httpx.Response(429),
        httpx.Response(200, json={"results": []}),
    ]
    assert await search_tavily(deps, "q") == []


@pytest.mark.parametrize("query", ["", "   ", "x" * 500])
async def test_tavily_rejects_bad_query(deps: ToolDeps, query: str) -> None:
    with pytest.raises(ValueError):
        await search_tavily(deps, query)


async def test_tavily_malformed_payload_returns_empty(
    deps: ToolDeps, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(TAVILY_URL).respond(200, json={"unexpected": True})
    assert await search_tavily(deps, "q") == []


# --- RSS ---------------------------------------------------------------------


async def test_rss_filters_by_date_and_https(deps: ToolDeps, respx_mock: respx.MockRouter) -> None:
    respx_mock.get(FEED_URL).respond(200, content=(FIXTURES / "placsp_sample.atom").read_bytes())
    since = datetime(2026, 12, 14, 7, 0, tzinfo=UTC)
    items = await fetch_rss(deps, [FeedSpec("placsp", FEED_URL)], since=since)
    titles = [i.title for i in items]
    assert len(items) == 2
    assert titles[0].startswith("Servicio de desarrollo de software")
    assert all(i.url.startswith("https://") for i in items)
    assert all(i.source == "placsp" for i in items)
    assert items[0].published_at is not None


async def test_rss_feed_failure_is_isolated(deps: ToolDeps, respx_mock: respx.MockRouter) -> None:
    respx_mock.get("https://down.example/feed").respond(404)
    respx_mock.get(FEED_URL).respond(200, content=(FIXTURES / "placsp_sample.atom").read_bytes())
    since = datetime(2026, 12, 14, 7, 0, tzinfo=UTC)
    items = await fetch_rss(
        deps,
        [FeedSpec("placsp", "https://down.example/feed"), FeedSpec("placsp", FEED_URL)],
        since=since,
    )
    assert len(items) == 2


async def test_rss_appends_codice_type_and_cpv(
    deps: ToolDeps, respx_mock: respx.MockRouter
) -> None:
    respx_mock.get(FEED_URL).respond(200, content=(FIXTURES / "placsp_codice.atom").read_bytes())
    since = datetime(2026, 12, 14, 7, 0, tzinfo=UTC)
    items = await fetch_rss(deps, [FeedSpec("placsp", FEED_URL)], since=since)
    snippets = {i.title: i.snippet for i in items}
    # CPV de proyecto y de lotes, sin duplicados, tras el summary original.
    assert snippets["Servicio de soporte para la gestión municipal"] == (
        "Id licitación: 10/2026; Importe: 80000 EUR; Estado: PUB; "
        "Tipo: Servicios; CPV: 72267000, 72611000"
    )
    assert snippets["Suministro de licencias"].endswith("Tipo: Suministros; CPV: 48000000")
    assert snippets["Limpieza de edificios"] == "Id licitación: 12/2026; Estado: PUB"


async def test_rss_garbage_returns_empty(deps: ToolDeps, respx_mock: respx.MockRouter) -> None:
    respx_mock.get(FEED_URL).respond(200, content=b"<<<not xml")
    assert await fetch_rss(deps, [FeedSpec("placsp", FEED_URL)], since=datetime.now(UTC)) == []


# --- Jina --------------------------------------------------------------------


async def test_jina_returns_sanitized_truncated_text(
    deps: ToolDeps, respx_mock: respx.MockRouter
) -> None:
    target = "https://contrataciondelestado.es/doc"
    route = respx_mock.get(f"{JINA_BASE}{target}").respond(200, text="Pliego​ " + "a" * 50_000)
    text = await read_with_jina(deps, target, max_chars=1000)
    assert text.startswith("Pliego a")
    assert "​" not in text
    assert len(text) < 1100
    assert "Authorization" not in route.calls.last.request.headers  # sin JINA_API_KEY


async def test_jina_sends_key_when_configured(deps: ToolDeps, respx_mock: respx.MockRouter) -> None:
    from pydantic import SecretStr

    d = with_settings(deps, jina_api_key=SecretStr("jina-secret"))
    target = "https://e.com/doc"
    route = respx_mock.get(f"{JINA_BASE}{target}").respond(200, text="ok")
    await read_with_jina(d, target)
    assert route.calls.last.request.headers["Authorization"] == "Bearer jina-secret"


async def test_jina_rejects_unsafe_url_without_request(
    deps: ToolDeps, respx_mock: respx.MockRouter
) -> None:
    with pytest.raises(UnsafeURLError):
        await read_with_jina(deps, "http://e.com/doc")

    async def private(host: str) -> list[str]:
        return ["10.0.0.1"]

    d = ToolDeps(client=deps.client, settings=deps.settings, resolver=private, sleep=no_sleep)
    with pytest.raises(UnsafeURLError):
        await read_with_jina(d, "https://e.com/doc")
    assert not respx_mock.calls


# --- Telegram ----------------------------------------------------------------


async def test_telegram_sends_markdownv2_payload(
    deps: ToolDeps, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(TG_URL).respond(200, json={"ok": True})
    sent = await send_telegram_message(deps, "*Hola* mundo\\!")
    assert sent == 1
    body = json.loads(route.calls.last.request.content)
    assert body["chat_id"] == "-1001234567890"
    assert body["parse_mode"] == "MarkdownV2"
    assert body["text"] == "*Hola* mundo\\!"
    assert body["link_preview_options"] == {"is_disabled": True}


async def test_telegram_splits_over_4096_chars(
    deps: ToolDeps, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(TG_URL).respond(200, json={"ok": True})
    sent = await send_telegram_message(deps, ("a" * 3000 + "\n\n") * 3)
    assert sent == 3
    assert route.call_count == 3


async def test_telegram_falls_back_to_plain_text_on_parse_error(
    deps: ToolDeps, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(TG_URL)
    route.side_effect = [
        httpx.Response(400, json={"ok": False, "description": "Bad Request: can't parse entities"}),
        httpx.Response(200, json={"ok": True}),
    ]
    await send_telegram_message(deps, "Total 1\\.000 \\(IVA\\)")
    fallback = json.loads(route.calls.last.request.content)
    assert "parse_mode" not in fallback
    assert fallback["text"] == "Total 1.000 (IVA)"


async def test_telegram_error_never_leaks_token(
    deps: ToolDeps, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(TG_URL).respond(401, json={"ok": False, "description": "Unauthorized"})
    with pytest.raises(TelegramError) as exc_info:
        await send_telegram_message(deps, "hola")
    assert "TEST-TOKEN" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None or "TEST-TOKEN" not in str(exc_info.value.__cause__)


async def test_telegram_dry_run_makes_no_request(
    deps: ToolDeps, respx_mock: respx.MockRouter
) -> None:
    d = with_settings(deps, dry_run=True)
    assert await send_telegram_message(d, "hola") == 0
    assert not respx_mock.calls


async def test_telegram_empty_message_not_sent(
    deps: ToolDeps, respx_mock: respx.MockRouter
) -> None:
    assert await send_telegram_message(deps, "  ") == 0
    assert not respx_mock.calls

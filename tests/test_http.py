from __future__ import annotations

import httpx
import pytest
import respx

from radar.http import request_with_retry

URL = "https://api.example.com/x"


class SleepRecorder:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


@pytest.fixture
def sleep() -> SleepRecorder:
    return SleepRecorder()


async def test_returns_on_success(respx_mock: respx.MockRouter, sleep: SleepRecorder) -> None:
    respx_mock.get(URL).respond(200, json={"ok": True})
    async with httpx.AsyncClient() as client:
        r = await request_with_retry(client, "GET", URL, sleep=sleep)
    assert r.json() == {"ok": True}
    assert sleep.calls == []


async def test_retries_on_429_then_succeeds(
    respx_mock: respx.MockRouter, sleep: SleepRecorder
) -> None:
    route = respx_mock.get(URL)
    route.side_effect = [
        httpx.Response(429, headers={"Retry-After": "2"}),
        httpx.Response(200, json={"ok": True}),
    ]
    async with httpx.AsyncClient() as client:
        r = await request_with_retry(client, "GET", URL, sleep=sleep, max_retries=3)
    assert r.status_code == 200
    assert route.call_count == 2
    assert sleep.calls == [2.0]  # respeta Retry-After


async def test_retry_after_is_capped(respx_mock: respx.MockRouter, sleep: SleepRecorder) -> None:
    respx_mock.get(URL).side_effect = [
        httpx.Response(429, headers={"Retry-After": "99999"}),
        httpx.Response(200),
    ]
    async with httpx.AsyncClient() as client:
        await request_with_retry(client, "GET", URL, sleep=sleep)
    assert sleep.calls[0] <= 60


async def test_retries_on_5xx_and_timeouts(
    respx_mock: respx.MockRouter, sleep: SleepRecorder
) -> None:
    route = respx_mock.get(URL)
    route.side_effect = [httpx.Response(503), httpx.ReadTimeout("slow"), httpx.Response(200)]
    async with httpx.AsyncClient() as client:
        r = await request_with_retry(client, "GET", URL, sleep=sleep, max_retries=3)
    assert r.status_code == 200
    assert route.call_count == 3


async def test_gives_up_after_max_retries(
    respx_mock: respx.MockRouter, sleep: SleepRecorder
) -> None:
    route = respx_mock.get(URL).respond(500)
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.HTTPStatusError):
            await request_with_retry(client, "GET", URL, sleep=sleep, max_retries=2)
    assert route.call_count == 3


async def test_does_not_retry_4xx(respx_mock: respx.MockRouter, sleep: SleepRecorder) -> None:
    route = respx_mock.get(URL).respond(401)
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.HTTPStatusError):
            await request_with_retry(client, "GET", URL, sleep=sleep)
    assert route.call_count == 1


async def test_rejects_oversized_body(respx_mock: respx.MockRouter, sleep: SleepRecorder) -> None:
    respx_mock.get(URL).respond(200, content=b"x" * 2000)
    async with httpx.AsyncClient() as client:
        with pytest.raises(ValueError, match="demasiado grande"):
            await request_with_retry(client, "GET", URL, sleep=sleep, max_bytes=1000)


async def test_size_cap_enforced_while_streaming(
    respx_mock: respx.MockRouter, sleep: SleepRecorder
) -> None:
    async def chunks():  # type: ignore[no-untyped-def]
        for _ in range(100):
            yield b"x" * 100  # sin Content-Length (chunked)

    respx_mock.get(URL).mock(return_value=httpx.Response(200, content=chunks()))
    async with httpx.AsyncClient() as client:
        with pytest.raises(ValueError, match="demasiado grande"):
            await request_with_retry(client, "GET", URL, sleep=sleep, max_bytes=1000)


async def test_total_timeout_per_attempt(
    respx_mock: respx.MockRouter, sleep: SleepRecorder
) -> None:
    import asyncio

    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200)

    respx_mock.get(URL).mock(side_effect=slow)
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.TimeoutException):
            await request_with_retry(
                client, "GET", URL, sleep=sleep, max_retries=0, total_timeout=0.05
            )

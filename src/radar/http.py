"""Cliente HTTP compartido con timeouts, reintentos con backoff y límite de tamaño."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from radar import __version__

logger = logging.getLogger(__name__)

USER_AGENT = f"radar-licitaciones/{__version__}"
MAX_RETRY_AFTER = 60.0
DEFAULT_MAX_BYTES = 25 * 1024 * 1024
DEFAULT_TOTAL_TIMEOUT = 90.0

Sleep = Callable[[float], Awaitable[None]]
_backoff = wait_exponential_jitter(initial=1, max=30)


class RetryableHTTPError(httpx.HTTPStatusError):
    """429 o 5xx: se reintenta."""


def build_client(timeout: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, connect=min(10.0, timeout)),
        limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        headers={"User-Agent": USER_AGENT},
        follow_redirects=False,
    )


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return min(max(float(raw), 0.0), MAX_RETRY_AFTER)
    except ValueError:
        return None


def _wait(state: RetryCallState) -> float:
    exc = state.outcome.exception() if state.outcome else None
    if isinstance(exc, RetryableHTTPError):
        delay = _retry_after(exc.response)
        if delay is not None:
            return delay
    return float(_backoff(state))


async def request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    max_retries: int = 3,
    max_bytes: int = DEFAULT_MAX_BYTES,
    total_timeout: float = DEFAULT_TOTAL_TIMEOUT,
    sleep: Sleep = asyncio.sleep,
    **kwargs: Any,
) -> httpx.Response:
    """Petición con reintentos en 429/5xx/errores de transporte. 4xx se propaga sin reintentar.

    El cuerpo se lee en streaming y se aborta al superar `max_bytes` (también en respuestas
    chunked o comprimidas); cada intento tiene un tiempo total máximo de `total_timeout`.
    """
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(max_retries + 1),
        wait=_wait,
        retry=retry_if_exception_type((RetryableHTTPError, httpx.TransportError)),
        sleep=sleep,
        reraise=True,
    ):
        with attempt:
            try:
                async with asyncio.timeout(total_timeout):
                    response = await _bounded_request(client, method, url, max_bytes, **kwargs)
            except TimeoutError as exc:
                raise httpx.ReadTimeout(f"Tiempo total superado ({total_timeout}s)") from exc
            status = response.status_code
            if status == 429 or status >= 500:
                raise RetryableHTTPError(
                    f"HTTP {status}", request=response.request, response=response
                )
            response.raise_for_status()
            return response
    raise AssertionError("unreachable")  # pragma: no cover


async def _bounded_request(
    client: httpx.AsyncClient, method: str, url: str, max_bytes: int, **kwargs: Any
) -> httpx.Response:
    async with client.stream(method, url, **kwargs) as streamed:
        declared = streamed.headers.get("Content-Length")
        if declared and declared.isdigit() and int(declared) > max_bytes:
            raise ValueError("Respuesta demasiado grande")
        body = bytearray()
        async for chunk in streamed.aiter_bytes():  # bytes ya descomprimidos
            body.extend(chunk)
            if len(body) > max_bytes:
                raise ValueError("Respuesta demasiado grande")
        headers = [
            (k, v)
            for k, v in streamed.headers.multi_items()
            if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")
        ]
        return httpx.Response(
            streamed.status_code,
            headers=headers,
            content=bytes(body),
            request=streamed.request,
        )

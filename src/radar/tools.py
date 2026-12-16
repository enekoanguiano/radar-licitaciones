"""Interfaces de herramientas externas (Tavily, RSS, Jina Reader, Telegram).

Son funciones deterministas, sin LLM, con dependencias explícitas (`ToolDeps`) para
poder mockearlas en tests. Los agentes las envuelven como tools de pydantic-ai.
"""

from __future__ import annotations

import asyncio
import logging
import xml.etree.ElementTree as ET  # noqa: N817 - expat >= 2.4.1 limita la expansión de entidades
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from time import struct_time
from typing import Any, Literal

import feedparser
import httpx
from pydantic import ValidationError

from radar.config import Settings
from radar.http import Sleep, request_with_retry
from radar.models import Source, TenderCandidate
from radar.security import (
    DEFAULT_MAX_CHARS,
    Resolver,
    _default_resolver,
    sanitize_untrusted,
    validate_public_url,
)
from radar.telegram_format import split_message, unescape_md_v2

logger = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
JINA_BASE = "https://r.jina.ai/"
TELEGRAM_API = "https://api.telegram.org"
MAX_QUERY_LENGTH = 400

# Feed Atom de la Plataforma de Contratación del Sector Público (licitaciones perfiles
# contratante, actualizado cada hora).
PLACSP_FEED = (
    "https://contrataciondelestado.es/sindicacion/sindicacion_643/"
    "licitacionesPerfilesContratanteCompleto3.atom"
)


@dataclass(frozen=True)
class FeedSpec:
    source: Source
    url: str


DEFAULT_FEEDS: tuple[FeedSpec, ...] = (FeedSpec("placsp", PLACSP_FEED),)


@dataclass
class ToolDeps:
    client: httpx.AsyncClient
    settings: Settings
    resolver: Resolver = field(default=_default_resolver)
    sleep: Sleep = field(default=asyncio.sleep)


class TelegramError(RuntimeError):
    """Fallo al enviar a Telegram. El mensaje nunca contiene el token."""


# --- Tavily -------------------------------------------------------------------


async def search_tavily(
    deps: ToolDeps,
    query: str,
    *,
    max_results: int = 10,
    include_domains: Sequence[str] | None = None,
    time_range: Literal["day", "week"] = "day",
) -> list[TenderCandidate]:
    """Búsqueda web reciente. Descarta resultados no https o mal formados."""
    query = query.strip()
    if not query or len(query) > MAX_QUERY_LENGTH:
        raise ValueError(f"La consulta debe tener entre 1 y {MAX_QUERY_LENGTH} caracteres")
    payload: dict[str, Any] = {
        "query": query,
        "topic": "general",
        "search_depth": "basic",
        "time_range": time_range,
        "max_results": max(1, min(max_results, 20)),
    }
    if include_domains:
        payload["include_domains"] = list(include_domains)
    response = await request_with_retry(
        deps.client,
        "POST",
        TAVILY_URL,
        json=payload,
        headers={"Authorization": f"Bearer {deps.settings.tavily_api_key.get_secret_value()}"},
        max_retries=deps.settings.max_retries,
        sleep=deps.sleep,
    )
    results = response.json().get("results")
    if not isinstance(results, list):
        logger.warning("Respuesta de Tavily sin 'results'")
        return []
    candidates: list[TenderCandidate] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        try:
            candidates.append(
                TenderCandidate(
                    url=str(item.get("url", "")),
                    title=str(item.get("title", "")),
                    snippet=str(item.get("content", "")),
                    source="tavily",
                )
            )
        except ValidationError:
            logger.debug("Resultado de Tavily descartado: URL no válida")
    return candidates


# --- RSS / Atom ---------------------------------------------------------------


def _entry_datetime(entry: Any) -> datetime | None:
    parsed: struct_time | None = entry.get("updated_parsed") or entry.get("published_parsed")
    if parsed is None:
        return None
    return datetime(*parsed[:6], tzinfo=UTC)


# Códigos de tipo de contrato de CODICE (cbc:TypeCode de cac:ProcurementProject).
_CONTRACT_TYPES = {"1": "Suministros", "2": "Servicios", "3": "Obras"}
_ATOM_NS = "{http://www.w3.org/2005/Atom}"
MAX_CPV_CODES = 10


def _codice_details(entry: ET.Element) -> str:
    """Tipo de contrato y CPV del bloque CODICE de una entrada PLACSP ("" si no hay)."""
    parts: list[str] = []
    type_code = entry.findtext(".//{*}ProcurementProject/{*}TypeCode")
    if type_code and type_code.strip() in _CONTRACT_TYPES:
        parts.append(f"Tipo: {_CONTRACT_TYPES[type_code.strip()]}")
    cpvs: list[str] = []
    for el in entry.iterfind(".//{*}RequiredCommodityClassification/{*}ItemClassificationCode"):
        code = (el.text or "").strip()
        if code.isdigit() and code not in cpvs:
            cpvs.append(code)
    if cpvs:
        parts.append("CPV: " + ", ".join(cpvs[:MAX_CPV_CODES]))
    return "; ".join(parts)


def _codice_by_entry_id(content: bytes) -> dict[str, str]:
    """Mapa id de entrada Atom -> detalles CODICE. feedparser descarta estos bloques."""
    try:
        # Mismos bytes que ya parsea feedparser (expat); ET no resuelve entidades externas.
        root = ET.fromstring(content)  # noqa: S314
    except ET.ParseError:
        return {}
    details: dict[str, str] = {}
    for entry in root.iter(f"{_ATOM_NS}entry"):
        entry_id = (entry.findtext(f"{_ATOM_NS}id") or "").strip()
        extra = _codice_details(entry)
        if entry_id and extra:
            details[entry_id] = extra
    return details


def _parse_feed(content: bytes, spec: FeedSpec, since: datetime) -> list[TenderCandidate]:
    parsed = feedparser.parse(content)
    codice = _codice_by_entry_id(content)
    items: list[TenderCandidate] = []
    for entry in parsed.entries:
        published = _entry_datetime(entry)
        if published is None or published < since:
            continue
        snippet = str(entry.get("summary", ""))
        extra = codice.get(str(entry.get("id", "")).strip())
        if extra:
            snippet = f"{snippet}; {extra}" if snippet else extra
        try:
            items.append(
                TenderCandidate(
                    url=str(entry.get("link", "")),
                    title=str(entry.get("title", "")),
                    snippet=snippet,
                    source=spec.source,
                    published_at=published,
                )
            )
        except ValidationError:
            logger.debug("Entrada de %s descartada: URL no válida", spec.source)
    return items


async def _fetch_one(deps: ToolDeps, spec: FeedSpec, since: datetime) -> list[TenderCandidate]:
    response = await request_with_retry(
        deps.client, "GET", spec.url, max_retries=deps.settings.max_retries, sleep=deps.sleep
    )
    return await asyncio.to_thread(_parse_feed, response.content, spec, since)


async def fetch_rss(
    deps: ToolDeps, feeds: Sequence[FeedSpec], *, since: datetime
) -> list[TenderCandidate]:
    """Descarga feeds en paralelo; el fallo de uno no afecta al resto."""
    results = await asyncio.gather(
        *(_fetch_one(deps, spec, since) for spec in feeds), return_exceptions=True
    )
    items: list[TenderCandidate] = []
    for spec, result in zip(feeds, results, strict=True):
        if isinstance(result, BaseException):
            logger.warning("Feed %s falló: %s", spec.url, type(result).__name__)
            continue
        items.extend(result)
    return items


# --- Jina Reader --------------------------------------------------------------


async def read_with_jina(deps: ToolDeps, url: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Texto limpio de una página vía Jina Reader, tras validar la URL (anti-SSRF)."""
    safe_url = await validate_public_url(url, resolver=deps.resolver)
    headers = {"Accept": "text/plain", "X-Return-Format": "markdown"}
    if deps.settings.jina_api_key is not None:
        headers["Authorization"] = f"Bearer {deps.settings.jina_api_key.get_secret_value()}"
    response = await request_with_retry(
        deps.client,
        "GET",
        f"{JINA_BASE}{safe_url}",
        headers=headers,
        max_retries=deps.settings.max_retries,
        max_bytes=5 * 1024 * 1024,
        sleep=deps.sleep,
    )
    return sanitize_untrusted(response.text, max_chars=max_chars)


# --- Telegram -----------------------------------------------------------------


def _telegram_description(exc: httpx.HTTPStatusError) -> str:
    try:
        return str(exc.response.json().get("description", ""))
    except ValueError:
        return ""


async def _post_telegram(deps: ToolDeps, payload: dict[str, Any]) -> None:
    token = deps.settings.telegram_bot_token.get_secret_value()
    await request_with_retry(
        deps.client,
        "POST",
        f"{TELEGRAM_API}/bot{token}/sendMessage",
        json=payload,
        max_retries=deps.settings.max_retries,
        sleep=deps.sleep,
    )


async def get_telegram_updates(
    deps: ToolDeps, *, offset: int | None, poll_seconds: int = 25
) -> list[dict[str, Any]]:
    """Long polling de `getUpdates`. Devuelve las actualizaciones (dicts) recibidas."""
    token = deps.settings.telegram_bot_token.get_secret_value()
    payload: dict[str, Any] = {"timeout": poll_seconds, "allowed_updates": ["message"]}
    if offset is not None:
        payload["offset"] = offset
    try:
        response = await request_with_retry(
            deps.client,
            "POST",
            f"{TELEGRAM_API}/bot{token}/getUpdates",
            json=payload,
            max_retries=deps.settings.max_retries,
            sleep=deps.sleep,
            timeout=poll_seconds + 15,  # Telegram mantiene la petición abierta a propósito
            total_timeout=poll_seconds + 30,
        )
    except httpx.HTTPStatusError as exc:
        raise TelegramError(
            f"getUpdates HTTP {exc.response.status_code}: {_telegram_description(exc)}"
        ) from None
    data = response.json()
    result = data.get("result") if isinstance(data, dict) else None
    if not isinstance(result, list):
        return []
    return [u for u in result if isinstance(u, dict)]


async def set_telegram_commands(deps: ToolDeps, commands: list[tuple[str, str]]) -> None:
    """Registra el menú de comandos que Telegram muestra al escribir «/»."""
    token = deps.settings.telegram_bot_token.get_secret_value()
    await request_with_retry(
        deps.client,
        "POST",
        f"{TELEGRAM_API}/bot{token}/setMyCommands",
        json={"commands": [{"command": c, "description": d} for c, d in commands]},
        max_retries=deps.settings.max_retries,
        sleep=deps.sleep,
    )


async def send_telegram_message(deps: ToolDeps, text: str) -> int:
    """Envía texto YA escapado en MarkdownV2, troceado a 4096. Devuelve nº de mensajes.

    En dry-run no hace ninguna petición. Si Telegram no puede parsear el Markdown,
    reenvía ese trozo como texto plano.
    """
    chunks = split_message(text)
    if not chunks:
        return 0
    if deps.settings.dry_run:
        logger.info("[dry-run] Telegram: %d mensaje(s) no enviados", len(chunks))
        return 0

    base = {
        "chat_id": deps.settings.telegram_chat_id,
        "link_preview_options": {"is_disabled": True},
    }
    for chunk in chunks:
        try:
            try:
                await _post_telegram(deps, {**base, "text": chunk, "parse_mode": "MarkdownV2"})
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 400 and "parse" in _telegram_description(exc):
                    logger.warning("MarkdownV2 rechazado por Telegram; reenviando como texto plano")
                    await _post_telegram(deps, {**base, "text": unescape_md_v2(chunk)})
                else:
                    raise
        except httpx.HTTPStatusError as exc:
            desc = _telegram_description(exc)
            raise TelegramError(f"Telegram respondió {exc.response.status_code}: {desc}") from None
        except httpx.HTTPError as exc:
            raise TelegramError(f"Error de red con Telegram: {type(exc).__name__}") from None
    return len(chunks)

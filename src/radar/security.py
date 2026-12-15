"""Validación de entradas no confiables: URLs (anti-SSRF), texto externo y logs."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
from collections.abc import Awaitable, Callable, Iterable
from urllib.parse import urlsplit

from radar.models import validate_https_url

DOC_OPEN = "<tender_document>"
DOC_CLOSE = "</tender_document>"
DEFAULT_MAX_CHARS = 20_000

Resolver = Callable[[str], Awaitable[list[str]]]

_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home.arpa")
# Zero-width, marcas bidi, word-joiner, BOM y soft hyphen (escapes \u en raw string).
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\u00ad]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BLANK_RUN_RE = re.compile(r"\n{3,}")
_DELIMITER_RE = re.compile(r"<\s*/?\s*tender_document\s*>", re.IGNORECASE)


class UnsafeURLError(ValueError):
    """La URL no es apta para ser descargada (esquema, host privado, etc.)."""


async def _default_resolver(host: str) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, 443)
    return [str(info[4][0]) for info in infos]


def _is_public_ip(raw: str) -> bool:
    ip = ipaddress.ip_address(raw.split("%", 1)[0])
    return ip.is_global and not ip.is_multicast


async def validate_public_url(url: str, *, resolver: Resolver = _default_resolver) -> str:
    """Rechaza URLs no https, con credenciales, hosts locales o que resuelven a IPs no públicas."""
    try:
        url = validate_https_url(url)
    except ValueError as exc:
        raise UnsafeURLError(str(exc)) from exc

    parts = urlsplit(url)
    if parts.username or parts.password:
        raise UnsafeURLError("URL con credenciales embebidas")

    host = (parts.hostname or "").lower().rstrip(".")
    if host == "localhost" or host.endswith(_BLOCKED_HOST_SUFFIXES):
        raise UnsafeURLError(f"Host local no permitido: {host}")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise UnsafeURLError("No se admiten IPs literales como host")

    try:
        ips = await resolver(host)
    except OSError as exc:
        raise UnsafeURLError(f"No se pudo resolver {host}") from exc
    if not ips or not all(_is_public_ip(ip) for ip in ips):
        raise UnsafeURLError(f"{host} resuelve a una IP no pública")
    return url


def sanitize_untrusted(text: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Limpia texto descargado antes de pasarlo a un LLM.

    Elimina caracteres invisibles/de control (vectores típicos de prompt injection oculta),
    neutraliza intentos de cerrar nuestros delimitadores y trunca.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE_RE.sub("", text)
    text = _CONTROL_RE.sub("", text)
    text = _DELIMITER_RE.sub("[etiqueta eliminada]", text)
    text = _BLANK_RUN_RE.sub("\n\n", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n\n[...texto truncado]"
    return text


def wrap_untrusted(text: str) -> str:
    return f"{DOC_OPEN}\n{text}\n{DOC_CLOSE}"


_SCHEME_URL_RE = re.compile(r"\b[a-z][a-z0-9+.-]*://\S*", re.IGNORECASE)
_WWW_RE = re.compile(r"\bwww\.\S*", re.IGNORECASE)
# Dominios con TLDs que Telegram autoenlaza; evita falsos positivos como "Node.js" o "2.0".
_DOMAIN_RE = re.compile(
    r"\b[\w-]+(?:\.[\w-]+)*\.(?:com|es|eu|net|org|io|info|cat|eus|gal|biz|xyz|app|dev|co|me|"
    r"ly|link|click|top|site|online|shop|ru|cn|tk|ai|gov|edu|int|pt|fr|de|it|uk|us)\b",
    re.IGNORECASE,
)
_MENTION_RE = re.compile(r"(?<![\w@])@([A-Za-z]\w{2,})")
_REMOVED = "[enlace eliminado]"


def defang(text: str) -> str:
    """Neutraliza todo lo que Telegram convertiría en enlace o mención clicable.

    Se aplica a cualquier texto influido por contenido externo antes de enviarlo.
    """
    text = _SCHEME_URL_RE.sub(_REMOVED, text)
    text = _WWW_RE.sub(_REMOVED, text)
    text = _DOMAIN_RE.sub(_REMOVED, text)
    return _MENTION_RE.sub(r"\1", text)


class RedactingFormatter(logging.Formatter):
    """Formatter que redacta secretos en el mensaje Y en tracebacks/stack info."""

    def __init__(self, fmt: str | None = None, *, secrets: Iterable[str] = ()) -> None:
        super().__init__(fmt)
        self._secrets = [s for s in secrets if s and len(s) >= 6]

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text


class RedactingFilter(logging.Filter):
    """Sustituye secretos por *** en cualquier registro de log."""

    def __init__(self, secrets: Iterable[str]) -> None:
        super().__init__()
        self._secrets = [s for s in secrets if s and len(s) >= 6]

    def redact(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        if self._secrets:
            record.msg = self.redact(record.getMessage())
            record.args = None
        return True

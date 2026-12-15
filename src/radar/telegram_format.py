"""Escapado MarkdownV2 de Telegram y troceo de mensajes (límite 4096)."""

from __future__ import annotations

import re

TELEGRAM_LIMIT = 4096
_SPECIALS = "_*[]()~`>#+-=|{}.!"
_ESCAPE_RE = re.compile("([" + re.escape("\\" + _SPECIALS) + "])")
_URL_ESCAPE_RE = re.compile(r"([)\\])")
_UNESCAPE_RE = re.compile(r"\\([" + re.escape("\\" + _SPECIALS) + "])")


def escape_md_v2(text: str) -> str:
    """Escapa TODO carácter especial de MarkdownV2 en texto dinámico."""
    return _ESCAPE_RE.sub(r"\\\1", text)


def escape_md_v2_url(url: str) -> str:
    """Dentro de (...) de un enlace solo hay que escapar ')' y '\\'."""
    return _URL_ESCAPE_RE.sub(r"\\\1", url)


def unescape_md_v2(text: str) -> str:
    """Inverso aproximado de escape_md_v2, para el fallback a texto plano."""
    return _UNESCAPE_RE.sub(r"\1", text)


def _safe_cut(text: str, limit: int) -> int:
    """Posición de corte <= limit que no deja una barra de escape huérfana."""
    cut = limit
    trailing = len(text[:cut]) - len(text[:cut].rstrip("\\"))
    if trailing % 2 == 1:
        cut -= 1
    return cut


def split_message(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """Trocea por párrafos, luego por líneas y, en último caso, corte duro seguro."""
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    rest = text
    while len(rest) > limit:
        window = rest[: limit + 1]
        cut = window.rfind("\n\n")
        sep_len = 2
        if cut <= 0:
            cut = window.rfind("\n")
            sep_len = 1
        if cut <= 0:
            cut = _safe_cut(rest, limit)
            sep_len = 0
        chunks.append(rest[:cut])
        rest = rest[cut + sep_len :]
    if rest:
        chunks.append(rest)
    return chunks

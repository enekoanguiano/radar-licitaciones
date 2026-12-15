from __future__ import annotations

import pytest

from radar.telegram_format import (
    TELEGRAM_LIMIT,
    escape_md_v2,
    escape_md_v2_url,
    split_message,
    unescape_md_v2,
)

SPECIALS = "_*[]()~`>#+-=|{}.!"


def test_escape_all_special_chars() -> None:
    out = escape_md_v2(SPECIALS)
    assert out == "".join("\\" + c for c in SPECIALS)


def test_escape_backslash_first() -> None:
    assert escape_md_v2("a\\b") == "a\\\\b"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Presupuesto: 120.000,50 €", "Presupuesto: 120\\.000,50 €"),
        ("Fecha (límite): 2027-01-15!", "Fecha \\(límite\\): 2027\\-01\\-15\\!"),
        ("sin especiales", "sin especiales"),
    ],
)
def test_escape_golden(raw: str, expected: str) -> None:
    assert escape_md_v2(raw) == expected


def test_escape_url_only_escapes_paren_and_backslash() -> None:
    assert escape_md_v2_url("https://e.com/a_(b)") == "https://e.com/a_(b\\)"


def test_unescape_roundtrip() -> None:
    raw = "Total: 1.000 (IVA_incl) #tag! a\\b"
    assert unescape_md_v2(escape_md_v2(raw)) == raw


def test_short_message_single_chunk() -> None:
    assert split_message("hola") == ["hola"]


def test_split_prefers_paragraph_boundaries() -> None:
    block = "x" * 3000
    chunks = split_message(f"{block}\n\n{block}")
    assert chunks == [block, block]


def test_split_respects_limit_for_long_lines() -> None:
    chunks = split_message("y" * 10_000)
    assert all(len(c) <= TELEGRAM_LIMIT for c in chunks)
    assert "".join(chunks) == "y" * 10_000


def test_split_never_breaks_escape_sequence() -> None:
    text = "\\." * 5000  # 10 000 chars, todo pares escapados
    chunks = split_message(text, limit=101)
    for c in chunks:
        assert len(c) <= 101
        # Ningún trozo termina en una barra huérfana.
        stripped = len(c) - len(c.rstrip("\\"))
        assert stripped % 2 == 0
    assert "".join(chunks) == text


def test_empty_message() -> None:
    assert split_message("   ") == []

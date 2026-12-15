"""Persistencia/deduplicación en SQLite con máquina de estados por URL.

pending  -> evaluated (terminal si no se notifica) -> notified
pending  -> failed tras MAX_ATTEMPTS fallos de evaluación

Una URL solo se excluye del Scout cuando ha llegado a un estado terminal, de modo que
un fallo a mitad de ejecución nunca pierde oportunidades.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from radar.models import TenderCandidate

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
_TRACKING_PARAMS = {"gclid", "fbclid", "mc_cid", "mc_eid", "ref", "_ga"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS seen_urls (
    url_hash   TEXT PRIMARY KEY,
    url        TEXT NOT NULL,
    title      TEXT NOT NULL DEFAULT '',
    source     TEXT NOT NULL DEFAULT '',
    status     TEXT NOT NULL CHECK (status IN ('pending','evaluated','notified','failed')),
    attempts   INTEGER NOT NULL DEFAULT 0,
    score      INTEGER,
    first_seen TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_seen_status_updated ON seen_urls(status, updated_at);
"""


class Status(StrEnum):
    PENDING = "pending"
    EVALUATED = "evaluated"
    NOTIFIED = "notified"
    FAILED = "failed"


TERMINAL = (Status.EVALUATED, Status.NOTIFIED, Status.FAILED)


def normalize_url(url: str) -> str:
    """Forma canónica para deduplicar: host en minúsculas, sin puerto por defecto,
    sin fragmento, sin parámetros de tracking y sin barra final."""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port
    netloc = host if port in (None, 443 if scheme == "https" else 80) else f"{host}:{port}"
    query = urlencode(
        [
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
        ]
    )
    path = parts.path.rstrip("/") if parts.path not in ("", "/") else ""
    return urlunsplit((scheme, netloc, path, query, ""))


def url_key(url: str) -> str:
    return hashlib.sha256(normalize_url(url).encode("utf-8")).hexdigest()


def _utcnow() -> datetime:
    return datetime.now(UTC)


class SeenStore:
    def __init__(
        self,
        path: Path,
        *,
        readonly: bool = False,
        now: Callable[[], datetime] = _utcnow,
    ) -> None:
        self.path = Path(path)
        self.readonly = readonly
        self._now = now
        if readonly:
            if self.path.exists():
                uri = self.path.resolve().as_uri() + "?mode=ro"
                self._conn = sqlite3.connect(uri, uri=True)
            else:
                self._conn = sqlite3.connect(":memory:")
                self._conn.executescript(_SCHEMA)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path)
            # Rollback journal: el .db queda autocontenido para hacer commit en git.
            self._conn.execute("PRAGMA journal_mode=DELETE")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # --- context manager ----------------------------------------------------
    def __enter__(self) -> SeenStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    # --- lectura ------------------------------------------------------------
    def status_of(self, url: str) -> Status | None:
        row = self._conn.execute(
            "SELECT status FROM seen_urls WHERE url_hash = ?", (url_key(url),)
        ).fetchone()
        return Status(row[0]) if row else None

    def counts(self) -> dict[str, int]:
        """Número de URLs por estado (solo los estados presentes)."""
        rows = self._conn.execute(
            "SELECT status, COUNT(*) FROM seen_urls GROUP BY status"
        ).fetchall()
        return {str(status): int(n) for status, n in rows}

    def filter_new(self, candidates: Iterable[TenderCandidate]) -> list[TenderCandidate]:
        """Devuelve candidatos nuevos o pendientes de reintento, sin duplicados."""
        result: list[TenderCandidate] = []
        batch_keys: set[str] = set()
        for c in candidates:
            key = url_key(c.url)
            if key in batch_keys:
                continue
            batch_keys.add(key)
            row = self._conn.execute(
                "SELECT status FROM seen_urls WHERE url_hash = ?", (key,)
            ).fetchone()
            if row is None or Status(row[0]) is Status.PENDING:
                result.append(c)
        return result

    # --- escritura (no-op en readonly) --------------------------------------
    def _write(self, sql: str, params: Iterable[tuple[object, ...]]) -> int:
        if self.readonly:
            return 0
        with self._conn:
            cur = self._conn.executemany(sql, list(params))
        return cur.rowcount

    def _ts(self) -> str:
        return self._now().isoformat()

    def mark_pending(self, candidates: Iterable[TenderCandidate]) -> None:
        ts = self._ts()
        self._write(
            "INSERT INTO seen_urls (url_hash, url, title, source, status, first_seen, updated_at) "
            "VALUES (?, ?, ?, ?, 'pending', ?, ?) ON CONFLICT(url_hash) DO NOTHING",
            ((url_key(c.url), c.url, c.title, c.source, ts, ts) for c in candidates),
        )

    def mark_evaluated(self, url: str, *, score: int) -> None:
        self._write(
            "UPDATE seen_urls SET status = 'evaluated', score = ?, updated_at = ? "
            "WHERE url_hash = ? AND status = 'pending'",
            [(score, self._ts(), url_key(url))],
        )

    def record_failure(self, url: str) -> None:
        self._write(
            "UPDATE seen_urls SET attempts = attempts + 1, updated_at = ?, "
            "status = CASE WHEN attempts + 1 >= ? THEN 'failed' ELSE status END "
            "WHERE url_hash = ? AND status = 'pending'",
            [(self._ts(), MAX_ATTEMPTS, url_key(url))],
        )

    def mark_failed(self, url: str) -> None:
        """Fallo permanente (p. ej. URL insegura): no se reintenta."""
        self._write(
            "UPDATE seen_urls SET status = 'failed', attempts = attempts + 1, updated_at = ? "
            "WHERE url_hash = ? AND status = 'pending'",
            [(self._ts(), url_key(url))],
        )

    def mark_notified(self, urls: Iterable[str]) -> None:
        ts = self._ts()
        self._write(
            "UPDATE seen_urls SET status = 'notified', updated_at = ? WHERE url_hash = ?",
            ((ts, url_key(u)) for u in urls),
        )

    def requeue(self, urls: Iterable[str]) -> None:
        """Devuelve a 'pending' URLs evaluadas pero no notificadas (p. ej. Telegram caído)."""
        ts = self._ts()
        self._write(
            "UPDATE seen_urls SET status = 'pending', updated_at = ? "
            "WHERE url_hash = ? AND status = 'evaluated'",
            ((ts, url_key(u)) for u in urls),
        )

    def prune(self, *, older_than_days: int) -> int:
        """Elimina filas terminales antiguas para que el .db no crezca sin límite."""
        cutoff = (self._now() - timedelta(days=older_than_days)).isoformat()
        removed = self._write(
            "DELETE FROM seen_urls WHERE status != 'pending' AND updated_at < ?",
            [(cutoff,)],
        )
        if removed:
            logger.info("Purgadas %d URLs antiguas", removed)
        return removed

    def vacuum(self) -> None:
        if not self.readonly:
            self._conn.execute("VACUUM")

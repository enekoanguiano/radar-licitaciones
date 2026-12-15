from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from radar.models import TenderCandidate
from radar.storage import MAX_ATTEMPTS, SeenStore, Status, normalize_url


def cand(url: str, title: str = "t") -> TenderCandidate:
    return TenderCandidate(url=url, title=title, source="tavily")


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 15, 7, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "data" / "seen_urls.db"


@pytest.fixture
def store(db_path: Path) -> SeenStore:
    s = SeenStore(db_path)
    yield s
    s.close()


# --- normalize_url ----------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("https://Example.COM/x", "https://example.com/x"),
        ("https://example.com/x?utm_source=tw&id=3", "https://example.com/x?id=3"),
        ("https://example.com/x#section", "https://example.com/x"),
        ("https://example.com/x/", "https://example.com/x"),
        ("https://example.com:443/x", "https://example.com/x"),
        ("https://example.com/x?gclid=1&fbclid=2", "https://example.com/x"),
    ],
)
def test_url_normalization_dedups_equivalents(a: str, b: str) -> None:
    assert normalize_url(a) == normalize_url(b)


def test_normalization_keeps_meaningful_query() -> None:
    assert normalize_url("https://e.com/x?id=1") != normalize_url("https://e.com/x?id=2")


# --- schema & lifecycle -----------------------------------------------------


def test_creates_parent_dir_and_schema_idempotent(db_path: Path) -> None:
    SeenStore(db_path).close()
    SeenStore(db_path).close()
    assert db_path.exists()


def test_uses_rollback_journal_not_wal(store: SeenStore, db_path: Path) -> None:
    mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "delete"


def test_filter_new_excludes_processed(store: SeenStore) -> None:
    a, b, c = cand("https://e.com/a"), cand("https://e.com/b"), cand("https://e.com/c")
    store.mark_pending([a, b])
    store.mark_evaluated(a.url, score=5)
    new = store.filter_new([a, b, c])
    # a ya evaluada -> fuera; b sigue pending -> se reintenta; c nueva.
    assert [x.url for x in new] == [b.url, c.url]


def test_filter_new_dedups_within_batch(store: SeenStore) -> None:
    new = store.filter_new([cand("https://e.com/a"), cand("https://E.com/a?utm_x=1")])
    assert len(new) == 1


def test_failed_attempts_become_terminal(store: SeenStore) -> None:
    a = cand("https://e.com/a")
    store.mark_pending([a])
    for _ in range(MAX_ATTEMPTS):
        store.record_failure(a.url)
    assert store.status_of(a.url) is Status.FAILED
    assert store.filter_new([a]) == []


def test_single_failure_keeps_pending(store: SeenStore) -> None:
    a = cand("https://e.com/a")
    store.mark_pending([a])
    store.record_failure(a.url)
    assert store.status_of(a.url) is Status.PENDING
    assert store.filter_new([a]) == [a]


def test_mark_failed_is_immediately_terminal(store: SeenStore) -> None:
    a = cand("https://e.com/a")
    store.mark_pending([a])
    store.mark_failed(a.url)
    assert store.status_of(a.url) is Status.FAILED


def test_requeue_returns_evaluated_to_pending(store: SeenStore) -> None:
    a, b = cand("https://e.com/a"), cand("https://e.com/b")
    store.mark_pending([a, b])
    store.mark_evaluated(a.url, score=9)
    store.mark_evaluated(b.url, score=9)
    store.mark_notified([b.url])
    store.requeue([a.url, b.url])
    assert store.status_of(a.url) is Status.PENDING
    assert store.status_of(b.url) is Status.NOTIFIED  # lo notificado no se toca


def test_mark_notified(store: SeenStore) -> None:
    a = cand("https://e.com/a")
    store.mark_pending([a])
    store.mark_evaluated(a.url, score=9)
    store.mark_notified([a.url])
    assert store.status_of(a.url) is Status.NOTIFIED


def test_mark_pending_does_not_downgrade(store: SeenStore) -> None:
    a = cand("https://e.com/a")
    store.mark_pending([a])
    store.mark_evaluated(a.url, score=9)
    store.mark_pending([a])
    assert store.status_of(a.url) is Status.EVALUATED


def test_status_of_unknown_is_none(store: SeenStore) -> None:
    assert store.status_of("https://e.com/zzz") is None


def test_persists_across_connections(db_path: Path) -> None:
    a = cand("https://e.com/a")
    with SeenStore(db_path) as s:
        s.mark_pending([a])
        s.mark_evaluated(a.url, score=8)
    with SeenStore(db_path) as s:
        assert s.status_of(a.url) is Status.EVALUATED


def test_prune_removes_old_terminal_rows(db_path: Path) -> None:
    clock = Clock()
    a, b = cand("https://e.com/a"), cand("https://e.com/b")
    with SeenStore(db_path, now=clock) as s:
        s.mark_pending([a, b])
        s.mark_evaluated(a.url, score=2)
        clock.now += timedelta(days=200)
        removed = s.prune(older_than_days=180)
        assert removed == 1  # b sigue pending -> no se purga
        assert s.status_of(a.url) is None
        assert s.status_of(b.url) is Status.PENDING


def test_sql_injection_in_url_is_harmless(store: SeenStore) -> None:
    evil = cand("https://e.com/x?q=');DROP%20TABLE%20seen_urls;--")
    store.mark_pending([evil])
    assert store.status_of(evil.url) is Status.PENDING


# --- readonly (dry-run) -----------------------------------------------------


def test_readonly_does_not_write(db_path: Path) -> None:
    a = cand("https://e.com/a")
    with SeenStore(db_path) as s:
        s.mark_pending([a])
    with SeenStore(db_path, readonly=True) as s:
        s.mark_evaluated(a.url, score=9)
        s.mark_notified([a.url])
        s.mark_pending([cand("https://e.com/new")])
        assert s.status_of(a.url) is Status.PENDING
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM seen_urls").fetchone()[0] == 1


def test_readonly_without_existing_db_does_not_create_file(db_path: Path) -> None:
    with SeenStore(db_path, readonly=True) as s:
        assert s.filter_new([cand("https://e.com/a")])
    assert not db_path.exists()


def test_counts_by_status(tmp_path: Path) -> None:
    from radar.models import TenderCandidate

    def c(n: int) -> TenderCandidate:
        return TenderCandidate(url=f"https://x.es/{n}", title=f"t{n}", source="placsp")

    with SeenStore(tmp_path / "s.db") as s:
        s.mark_pending([c(1), c(2), c(3)])
        s.mark_evaluated(c(2).url, score=8)
        s.mark_notified([c(3).url])
        assert s.counts() == {"pending": 1, "evaluated": 1, "notified": 1}

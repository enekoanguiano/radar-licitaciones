"""Orquestación: Scout → Evaluator → Briefing, con persistencia de estado."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic_ai.models import Model

from radar.agents.briefing import build_briefing_agent, run_briefing, select_for_briefing
from radar.agents.evaluator import build_evaluator_agent, evaluate_all
from radar.agents.scout import build_scout_agent, run_scout
from radar.config import Settings
from radar.profile import Profile, load_profile
from radar.storage import SeenStore
from radar.tools import DEFAULT_FEEDS, FeedSpec, TelegramError, ToolDeps

logger = logging.getLogger(__name__)

PRUNE_AFTER_DAYS = 180


def _utcnow() -> datetime:
    return datetime.now(UTC)


def lookback_since(now: datetime) -> datetime:
    """24h entre semana; el lunes, 72h para cubrir el fin de semana (cron L-V)."""
    hours = 72 if now.weekday() == 0 else 24
    return now - timedelta(hours=hours)


@dataclass
class PipelineDeps:
    settings: Settings
    tools: ToolDeps
    store: SeenStore
    scout_model: Model | str
    evaluator_model: Model | str
    briefing_model: Model | str
    feeds: Sequence[FeedSpec] = DEFAULT_FEEDS
    # None: el de `settings.profile_path`, o el perfil por defecto.
    profile: Profile | None = None
    now: Callable[[], datetime] = field(default=_utcnow)


@dataclass(frozen=True)
class RunReport:
    candidates: int
    evaluated: int
    selected: int
    messages: int
    dry_run: bool
    briefing_text: str = ""


async def run_pipeline(deps: PipelineDeps) -> RunReport:
    settings = deps.settings
    profile = deps.profile or load_profile(settings.profile_path)
    now = deps.now()
    since = lookback_since(now)
    time_range: Literal["day", "week"] = "day" if now - since <= timedelta(hours=24) else "week"
    logger.info("Radar: buscando desde %s (dry_run=%s)", since.isoformat(), settings.dry_run)

    candidates = await run_scout(
        agent=build_scout_agent(deps.scout_model, profile),
        tool_deps=deps.tools,
        store=deps.store,
        since=since,
        max_tenders=settings.max_tenders,
        feeds=deps.feeds,
        time_range=time_range,
        profile=profile,
    )

    evaluated = await evaluate_all(
        build_evaluator_agent(deps.evaluator_model, profile),
        deps.tools,
        deps.store,
        candidates,
        concurrency=settings.max_concurrency,
    )
    selected = select_for_briefing(evaluated, min_score=settings.min_score)

    try:
        outcome = await run_briefing(
            build_briefing_agent(deps.briefing_model, profile),
            deps.tools,
            evaluated,
            evaluated_count=len(evaluated),
            today=now.date(),
        )
    except TelegramError:
        # No perder oportunidades: se reevaluarán y notificarán en la próxima ejecución.
        deps.store.requeue(t.url for t in selected)
        raise

    deps.store.mark_notified(outcome.sent_urls)
    deps.store.prune(older_than_days=PRUNE_AFTER_DAYS)

    report = RunReport(
        candidates=len(candidates),
        evaluated=len(evaluated),
        selected=len(selected),
        messages=outcome.messages,
        dry_run=settings.dry_run,
        briefing_text=outcome.text,
    )
    logger.info("Radar terminado: %s", report)
    return report

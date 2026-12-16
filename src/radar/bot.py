"""Bot de Telegram con comandos: `python -m radar.bot` (escucha mientras está en marcha).

Comandos: /radar [N] busca ahora y envía el resumen, /estado, /ayuda.

Solo obedece al chat de TELEGRAM_CHAT_ID. Las búsquedas bajo demanda envían a Telegram
pero NO escriben la BD: el estado oficial lo lleva la ejecución diaria de GitHub Actions,
y así la copia local de `seen_urls.db` nunca entra en conflicto con la del repositorio.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import ValidationError
from pydantic_ai.models import Model

from radar.__main__ import _configure_logging, print_config_errors, profile_is_valid
from radar.config import Settings
from radar.http import build_client
from radar.llm import build_model
from radar.pipeline import PipelineDeps, RunReport, run_pipeline
from radar.storage import SeenStore
from radar.telegram_format import escape_md_v2
from radar.tools import (
    TelegramError,
    ToolDeps,
    get_telegram_updates,
    send_telegram_message,
    set_telegram_commands,
)

logger = logging.getLogger(__name__)

MAX_ON_DEMAND = 50
_COUNT_RE = re.compile(r"[0-9]{1,6}")  # solo dígitos ASCII
RETRY_DELAY = 5.0

COMMANDS: list[tuple[str, str]] = [
    ("radar", "Buscar licitaciones ahora (opcional: número máximo)"),
    ("estado", "Ver si hay una búsqueda en curso y el resumen de la base de datos"),
    ("ayuda", "Ver los comandos disponibles"),
]
HELP = (
    "📡 Radar de Licitaciones\n\n"
    "/radar — busca ahora y te envía el resumen (2-4 min)\n"
    "/radar 10 — igual, evaluando como máximo 10 licitaciones\n"
    "/estado — búsqueda en curso, última búsqueda y base de datos\n"
    "/ayuda — esta ayuda"
)
_STATUS_LABELS = {
    "notified": "notificadas",
    "evaluated": "evaluadas",
    "pending": "pendientes",
    "failed": "fallidas",
}

Runner = Callable[[int], Awaitable[RunReport]]


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class LastRun:
    finished_at: datetime
    report: RunReport | None = None
    error: str | None = None


class RadarBot:
    def __init__(
        self,
        *,
        tools: ToolDeps,
        runner: Runner,
        counts: Callable[[], Mapping[str, int]],
        now: Callable[[], datetime] = _utcnow,
    ) -> None:
        self.tools = tools
        self.runner = runner
        self.counts = counts
        self.now = now
        self.offset: int | None = None
        self.task: asyncio.Task[None] | None = None
        self.last: LastRun | None = None

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    # --- seguridad ------------------------------------------------------------
    def _authorized(self, chat: Mapping[str, Any]) -> bool:
        expected = self.tools.settings.telegram_chat_id
        if expected.startswith("@"):
            return f"@{chat.get('username', '')}".lower() == expected.lower()
        return str(chat.get("id")) == expected

    # --- respuestas -------------------------------------------------------------
    async def reply(self, text: str) -> None:
        await send_telegram_message(self.tools, escape_md_v2(text))

    async def _safe_reply(self, text: str) -> None:
        try:
            await self.reply(text)
        except TelegramError as exc:
            logger.error("No se pudo responder en Telegram: %s", exc)

    # --- comandos -------------------------------------------------------------
    async def handle(self, update: Mapping[str, Any]) -> None:
        message = update.get("message")
        if not isinstance(message, dict):
            return
        chat = message.get("chat")
        if not isinstance(chat, dict) or not self._authorized(chat):
            logger.warning("Mensaje ignorado: chat no autorizado")
            return
        text = message.get("text")
        if not isinstance(text, str) or not text.startswith("/"):
            return
        head, *args = text.split()
        command = head[1:].split("@", 1)[0].lower()
        logger.info("Comando recibido: /%s", command)
        if command in ("start", "ayuda", "help"):
            await self.reply(HELP)
        elif command == "radar":
            await self._cmd_radar(args)
        elif command == "estado":
            await self.reply(self._status_text())
        else:
            await self.reply("No conozco ese comando. Escribe /ayuda para ver los disponibles.")

    async def _cmd_radar(self, args: Sequence[str]) -> None:
        default = min(self.tools.settings.max_tenders, MAX_ON_DEMAND)
        if not args:
            n = default
        elif len(args) == 1 and _COUNT_RE.fullmatch(args[0]) and int(args[0]) >= 1:
            n = min(int(args[0]), MAX_ON_DEMAND)
        else:
            await self.reply(f"Uso: /radar o /radar N (N entre 1 y {MAX_ON_DEMAND}).")
            return
        if self.running:
            await self.reply("⏳ Ya hay una búsqueda en curso. Consulta /estado.")
            return
        await self.reply(f"🔎 Buscando licitaciones (máximo {n})… tardará unos minutos.")
        self.task = asyncio.create_task(self._run(n))

    async def _run(self, n: int) -> None:
        try:
            report = await self.runner(n)
        except Exception as exc:  # noqa: BLE001 - el bot sigue vivo aunque falle una búsqueda
            name = type(exc).__name__
            logger.exception("La búsqueda bajo demanda falló")
            self.last = LastRun(finished_at=self.now(), error=name)
            # Solo el tipo de error: el mensaje podría contener datos internos.
            await self._safe_reply(f"❌ La búsqueda falló ({name}). Mira la consola del bot.")
            return
        self.last = LastRun(finished_at=self.now(), report=report)
        min_score = self.tools.settings.min_score
        await self._safe_reply(
            f"✅ Búsqueda terminada: {report.evaluated} evaluadas, "
            f"{report.selected} con encaje ≥ {min_score}."
        )

    def _status_text(self) -> str:
        lines = ["📊 Estado del radar", ""]
        lines.append(f"Búsqueda en curso: {'sí' if self.running else 'no'}")
        if self.last is None:
            lines.append("Última búsqueda: ninguna desde que arrancó el bot")
        else:
            when = self.last.finished_at.astimezone().strftime("%d/%m %H:%M")
            if self.last.report is not None:
                r = self.last.report
                lines.append(
                    f"Última búsqueda ({when}): {r.evaluated} evaluadas, {r.selected} seleccionadas"
                )
            else:
                lines.append(f"Última búsqueda ({when}): falló ({self.last.error})")
        try:
            counts = self.counts()
        except Exception as exc:  # noqa: BLE001
            lines.append(f"Base de datos: no disponible ({type(exc).__name__})")
        else:
            parts = [f"{counts.get(k, 0)} {label}" for k, label in _STATUS_LABELS.items()]
            lines.append("Base de datos: " + " · ".join(parts))
        return "\n".join(lines)

    # --- sondeo ---------------------------------------------------------------
    async def skip_backlog(self) -> None:
        """Descarta los comandos enviados mientras el bot estaba apagado."""
        updates = await get_telegram_updates(self.tools, offset=-1, poll_seconds=0)
        ids = [u["update_id"] for u in updates if isinstance(u.get("update_id"), int)]
        if ids:
            self.offset = max(ids) + 1

    async def poll_once(self, *, poll_seconds: int = 25) -> None:
        updates = await get_telegram_updates(
            self.tools, offset=self.offset, poll_seconds=poll_seconds
        )
        for update in updates:
            update_id = update.get("update_id")
            if isinstance(update_id, int):
                # Se confirma antes de procesar: un comando que falla no se repite en bucle.
                self.offset = update_id + 1
            try:
                await self.handle(update)
            except Exception:  # noqa: BLE001
                logger.exception("Error procesando un mensaje de Telegram")

    async def run_forever(self) -> None:
        try:
            await set_telegram_commands(self.tools, COMMANDS)
        except Exception as exc:  # noqa: BLE001 - el menú es opcional
            logger.warning("No se pudo registrar el menú de comandos (%s)", type(exc).__name__)
        await self.skip_backlog()
        logger.info("Bot escuchando en Telegram. Pulsa Ctrl+C para pararlo.")
        while True:
            try:
                await self.poll_once()
            except Exception as exc:  # noqa: BLE001 - cortes de red: reintentar
                logger.warning(
                    "Fallo consultando Telegram (%s); reintento en %.0f s",
                    type(exc).__name__,
                    RETRY_DELAY,
                )
                await self.tools.sleep(RETRY_DELAY)


async def run_radar_now(
    settings: Settings, client: httpx.AsyncClient, model: Model | str, *, max_tenders: int
) -> RunReport:
    """Ejecuta el radar completo y envía a Telegram, sin escribir la BD."""
    run_settings = settings.model_copy(update={"dry_run": False, "max_tenders": max_tenders})
    with SeenStore(run_settings.db_path, readonly=True) as store:
        deps = PipelineDeps(
            settings=run_settings,
            tools=ToolDeps(client=client, settings=run_settings),
            store=store,
            scout_model=model,
            evaluator_model=model,
            briefing_model=model,
        )
        return await run_pipeline(deps)


async def _serve(settings: Settings) -> None:
    model = build_model(settings)
    async with build_client(settings.http_timeout) as client:

        async def runner(n: int) -> RunReport:
            return await run_radar_now(settings, client, model, max_tenders=n)

        def counts() -> dict[str, int]:
            with SeenStore(settings.db_path, readonly=True) as store:
                return store.counts()

        bot = RadarBot(
            tools=ToolDeps(client=client, settings=settings), runner=runner, counts=counts
        )
        await bot.run_forever()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="radar-bot", description="Bot de Telegram del radar")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    try:
        settings = Settings(dry_run=False)
    except ValidationError as exc:
        _configure_logging(None, args.verbose)
        print_config_errors(exc)
        return 2
    _configure_logging(settings, args.verbose)
    if not profile_is_valid(settings):
        return 2
    try:
        asyncio.run(_serve(settings))
    except KeyboardInterrupt:
        logger.info("Bot detenido.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

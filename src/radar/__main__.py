"""CLI: `python -m radar [--dry-run] [--max N] [-v]`.

Códigos de salida: 0 ok · 1 fallo de ejecución (p. ej. Telegram) · 2 configuración inválida.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from radar.config import Settings
from radar.http import build_client
from radar.llm import build_model
from radar.pipeline import PipelineDeps, RunReport, run_pipeline
from radar.profile import ProfileError, load_profile
from radar.security import RedactingFilter, RedactingFormatter
from radar.storage import SeenStore
from radar.tools import TelegramError, ToolDeps

logger = logging.getLogger("radar")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="radar", description="Radar diario de licitaciones")
    p.add_argument("--dry-run", action="store_true", help="No envía a Telegram ni escribe la BD")
    p.add_argument("--max", type=int, dest="max_tenders", help="Máximo de licitaciones a evaluar")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def _configure_logging(settings: Settings | None, verbose: bool) -> None:
    secrets: list[str] = []
    if settings is not None:
        secrets = [
            s.get_secret_value()
            for s in (
                settings.telegram_bot_token,
                settings.tavily_api_key,
                settings.jina_api_key,
                settings.anthropic_api_key,
                settings.gemini_api_key,
            )
            if s is not None
        ]
    handler = logging.StreamHandler(sys.stderr)
    # El formatter redacta también tracebacks; el filtro cubre mensajes con args.
    handler.setFormatter(
        RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s", secrets=secrets)
    )
    handler.addFilter(RedactingFilter(secrets))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    # -v solo detalla nuestro código, no el de las librerías.
    logging.getLogger("radar").setLevel(logging.DEBUG if verbose else logging.INFO)
    # Las librerías HTTP registran URLs completas (el token de Telegram va en la ruta).
    for noisy in (
        "httpx",
        "httpx2",
        "httpcore",
        "httpcore2",
        "anthropic",
        "google_genai",
        "asyncio",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def print_config_errors(exc: ValidationError) -> None:
    # Solo nombres de campo y mensaje: nunca los valores de entrada.
    for err in exc.errors(include_input=False, include_url=False):
        field = ".".join(str(p) for p in err["loc"]) or "config"
        print(f"Configuración inválida: {field.upper()}: {err['msg']}", file=sys.stderr)


def profile_is_valid(settings: Settings) -> bool:
    """Valida el perfil del cliente antes de gastar llamadas a APIs."""
    try:
        load_profile(settings.profile_path)
    except ProfileError as exc:
        print(f"Configuración inválida: PROFILE_PATH: {exc}", file=sys.stderr)
        return False
    return True


def _load_settings(args: argparse.Namespace) -> Settings:
    overrides: dict[str, object] = {}
    if args.dry_run:
        overrides["dry_run"] = True
    if args.max_tenders is not None:
        overrides["max_tenders"] = args.max_tenders
    return Settings(**overrides)  # type: ignore[arg-type]


async def _run(settings: Settings) -> RunReport:
    model = build_model(settings)
    async with build_client(settings.http_timeout) as client:
        with SeenStore(settings.db_path, readonly=settings.dry_run) as store:
            deps = PipelineDeps(
                settings=settings,
                tools=ToolDeps(client=client, settings=settings),
                store=store,
                scout_model=model,
                evaluator_model=model,
                briefing_model=model,
            )
            report = await run_pipeline(deps)
            store.vacuum()
            return report


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        settings = _load_settings(args)
    except ValidationError as exc:
        _configure_logging(None, args.verbose)
        print_config_errors(exc)
        return 2

    _configure_logging(settings, args.verbose)
    if not profile_is_valid(settings):
        return 2
    try:
        report = asyncio.run(_run(settings))
    except TelegramError as exc:
        logger.error("No se pudo enviar el resumen: %s", exc)
        return 1
    except Exception:
        logger.exception("Fallo inesperado del radar")
        return 1

    if settings.dry_run:
        print(report.briefing_text or "(sin resumen)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

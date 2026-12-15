from __future__ import annotations

import logging
import os

import radar  # noqa: F401  (importar el paquete fija las variables de pydantic-ai)
from radar.__main__ import _configure_logging


def test_pydantic_ai_banner_and_version_check_disabled() -> None:
    assert "PYDANTIC_AI_NO_BANNER" in os.environ
    assert "PYDANTIC_AI_NO_VERSION_CHECK" in os.environ


def test_verbose_does_not_flood_with_http_library_logs() -> None:
    _configure_logging(None, verbose=True)
    assert logging.getLogger("radar").getEffectiveLevel() == logging.DEBUG
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "google_genai", "asyncio"):
        assert logging.getLogger(noisy).getEffectiveLevel() >= logging.WARNING, noisy

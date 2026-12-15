"""Radar de Licitaciones: pipeline multi-agente de licitaciones públicas."""

import os

__version__ = "0.1.0"

# En un cron no queremos el banner de pydantic-ai ni su consulta diaria de versión
# (una petición extra a info.pydantic.dev en cada ejecución).
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

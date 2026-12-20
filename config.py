"""Utilidades de configuración y carga ligera de variables desde .env."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_ENV_PATH = Path(__file__).resolve().parent / ".env"


def load_dotenv(env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Carga pares KEY=VALUE desde .env sin sobrescribir variables ya definidas."""
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

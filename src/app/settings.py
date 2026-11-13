"""Load ``app.yaml`` (the application's own settings, separate from config.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.config import PROJECT_ROOT

DEFAULT_APP_CONFIG = PROJECT_ROOT / "app.yaml"


def load_app_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path is not None else DEFAULT_APP_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"App settings not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        settings = yaml.safe_load(file)
    if not isinstance(settings, dict):
        raise ValueError(f"{path} must contain key: value settings.")
    return settings

"""Load project settings from ``config.yaml``.

Why a config file?
------------------
A pattern recognition project is full of *tunable* numbers: window length,
confidence thresholds, hyperparameter grids, random seeds. If these are
scattered through the code, experiments become hard to reproduce and hard to
change. Keeping them in one YAML file means:

* every experiment is described by one readable file,
* you can change a parameter without touching code,
* the random seed is shared, so results are reproducible.

Usage::

    from src.config import load_config, project_path

    cfg = load_config()
    print(cfg["camera"]["index"])
    raw_dir = project_path(cfg["paths"]["raw_data"])
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# The project root is the folder that contains this "src" package.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML config file and return it as a nested dictionary.

    Args:
        config_path: Path to a YAML file. ``None`` means the default
            ``config.yaml`` in the project root.

    Returns:
        The settings as a dictionary, e.g. ``cfg["camera"]["width"]``.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the file is empty or not a YAML mapping.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Config file {path} must contain key: value settings.")
    return config


def project_path(relative_path: str | Path) -> Path:
    """Turn a path from the config (relative to the project root) into an absolute path.

    This lets you run scripts from any working directory: the paths always
    point inside the project folder.
    """
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def mediapipe_model_path(config: dict[str, Any], modality: str) -> Path:
    """Return the full path of a MediaPipe ``.task`` model file.

    Args:
        config: The loaded config dictionary.
        modality: ``"hand"`` or ``"face"``.
    """
    model_dir = project_path(config["paths"]["mediapipe_models"])
    filename = config["mediapipe_models"][modality]["filename"]
    return model_dir / filename

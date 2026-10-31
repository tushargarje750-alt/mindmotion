"""Tests for loading config.yaml."""

from pathlib import Path

import pytest

from src.config import PROJECT_ROOT, load_config, mediapipe_model_path, project_path


def test_default_config_loads_required_sections() -> None:
    config = load_config()
    for section in ["random_state", "paths", "mediapipe_models", "camera", "landmarker"]:
        assert section in config


def test_intents_match_the_spec() -> None:
    config = load_config()
    assert config["intents"] == [
        "idle", "move", "left_click", "right_click",
        "scroll", "drag", "cancel", "confused",
    ]


def test_project_path_is_inside_project() -> None:
    assert project_path("data/raw") == PROJECT_ROOT / "data" / "raw"


def test_model_paths_point_to_task_files() -> None:
    config = load_config()
    for modality in ["hand", "face"]:
        path = mediapipe_model_path(config, modality)
        assert path.suffix == ".task"
        assert path.parent == project_path(config["paths"]["mediapipe_models"])


def test_model_urls_are_official_google_storage() -> None:
    config = load_config()
    for info in config["mediapipe_models"].values():
        assert info["url"].startswith("https://storage.googleapis.com/mediapipe-models/")


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")

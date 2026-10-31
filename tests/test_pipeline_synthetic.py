"""End-to-end check: fake recordings -> frame table -> window table.

This test grows with each phase (training and evaluation are added later).
It uses a tiny synthetic dataset so it runs in a few seconds.
"""

import numpy as np
import pytest

from src.config import load_config
from src.dataset.build_dataset import FRAME_TABLE_NAME, WINDOW_TABLE_NAME, build
from src.dataset.synthetic import generate_dataset
from src.features.window_features import window_feature_names

CONFIG = load_config()


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    generate_dataset(CONFIG, root, n_participants=2, reps=1, sequence_reps=1, seed=7)
    frames, windows = build(root / "raw", root / "calibration", root / "processed", CONFIG)
    return root, frames, windows


def test_files_are_written(tables) -> None:
    root, _, _ = tables
    assert len(list((root / "raw").glob("*.parquet"))) == 4      # 2 people x 2 sessions
    assert len(list((root / "calibration").glob("*.joblib"))) == 2
    assert (root / "processed" / FRAME_TABLE_NAME).exists()
    assert (root / "processed" / WINDOW_TABLE_NAME).exists()


def test_every_intent_has_windows_for_every_participant(tables) -> None:
    _, _, windows = tables
    trials = windows[windows["meta_session_type"] == "trials"]
    counts = trials.groupby(["meta_participant", "meta_intent"]).size()
    assert len(counts) == 2 * len(CONFIG["intents"])
    assert counts.min() > 0


def test_window_features_are_finite(tables) -> None:
    _, _, windows = tables
    values = windows[window_feature_names()].to_numpy(dtype=float)
    assert np.isfinite(values).all()


def test_sequence_windows_know_their_task_and_step(tables) -> None:
    _, _, windows = tables
    sequence = windows[windows["meta_session_type"] == "sequence"]
    assert len(sequence) > 0
    assert (sequence["meta_step"] >= 0).all()
    assert set(sequence["meta_task"]) <= set(CONFIG["sequence_tasks"])


def test_synthetic_patterns_reach_the_window_features(tables) -> None:
    """The fake people follow fixed rules; the features must reflect them."""
    _, _, windows = tables
    means = windows[windows["meta_session_type"] == "trials"].groupby("meta_intent").mean(
        numeric_only=True
    )
    assert means.loc["cancel", "face_head_shake_score"] > means.loc["move", "face_head_shake_score"]
    assert means.loc["drag", "hand_pinch_index_duration"] > means.loc["left_click", "hand_pinch_index_duration"]
    assert means.loc["right_click", "hand_pinch_middle_events"] > means.loc["left_click", "hand_pinch_middle_events"]
    assert means.loc["idle", "hand_present_ratio"] < means.loc["move", "hand_present_ratio"]
    assert means.loc["cancel", "hand_palm_normal_z_mean"] < means.loc["move", "hand_palm_normal_z_mean"]
    assert means.loc["confused", "gaze_dispersion"] > means.loc["move", "gaze_dispersion"]


def test_calibration_finds_the_target_zone(tables) -> None:
    _, _, windows = tables
    trials = windows[windows["meta_session_type"] == "trials"]
    fixating = trials[trials["meta_intent"].isin(["move", "left_click", "right_click"])]
    accuracy = (fixating["gaze_zone_mode"] == fixating["meta_target_zone"]).mean()
    assert accuracy > 0.8

"""Tests for sliding windows and temporal features, with hand-made sequences."""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features.frame_features import MODALITY_PREFIXES, frame_feature_names
from src.features.window_features import (
    WINDOW_META_COLUMNS,
    gaze_behaviour_features,
    hand_motion_features,
    label_window,
    masked_statistics,
    moving_average,
    oscillation_score,
    pinch_features,
    session_windows,
    window_feature_names,
    window_starts,
)

SETTINGS = load_config()["windows"]
FPS = 30


def times(n: int) -> np.ndarray:
    return np.arange(n) / FPS


# ----------------------------------------------------------------------
# Names and window positions
# ----------------------------------------------------------------------


def test_window_feature_names_unique_and_prefixed() -> None:
    names = window_feature_names()
    assert len(names) == len(set(names))
    assert all(name.startswith(MODALITY_PREFIXES) for name in names)


def test_window_starts() -> None:
    starts = window_starts(100, 30, 5)
    assert starts[0] == 0 and starts[-1] == 70 and len(starts) == 15
    assert window_starts(20, 30, 5) == []          # too short for one window
    assert window_starts(30, 30, 5) == [0]


# ----------------------------------------------------------------------
# Statistics with missing frames
# ----------------------------------------------------------------------


def test_masked_statistics_ignore_invalid_frames() -> None:
    values = np.array([[1.0], [0.0], [3.0], [0.0], [5.0]])  # zeros = "no detection"
    valid = np.array([True, False, True, False, True])
    stats = masked_statistics(values, valid)
    assert stats["mean"][0] == pytest.approx(3.0)            # (1 + 3 + 5) / 3, not 9 / 5
    assert stats["min"][0] == 1.0 and stats["max"][0] == 5.0
    assert stats["delta"][0] == pytest.approx(4.0)            # last valid - first valid


def test_masked_statistics_with_no_valid_frames_are_zero() -> None:
    stats = masked_statistics(np.ones((4, 2)), np.zeros(4, dtype=bool))
    assert all((stats[name] == 0).all() for name in stats)


# ----------------------------------------------------------------------
# Hand motion and pinches
# ----------------------------------------------------------------------


def test_constant_horizontal_motion() -> None:
    n = 31
    x = 0.2 + 0.3 * times(n)          # 0.3 screen-widths per second, to the right
    y = np.full(n, 0.5)
    present = np.ones(n, dtype=bool)
    result = hand_motion_features(x, y, present, times(n))
    assert result["hand_index_speed_mean"] == pytest.approx(0.3)
    assert result["hand_path_length"] == pytest.approx(0.3)   # moved for exactly 1 s
    assert result["hand_move_dir_x"] == pytest.approx(1.0)
    assert result["hand_move_dir_y"] == pytest.approx(0.0)
    assert result["hand_index_accel_mean"] == pytest.approx(0.0, abs=1e-6)


def test_vertical_velocity_sign_gives_scroll_direction() -> None:
    n = 31
    down = hand_motion_features(np.full(n, 0.5), 0.3 + 0.2 * times(n), np.ones(n, bool), times(n))
    up = hand_motion_features(np.full(n, 0.5), 0.7 - 0.2 * times(n), np.ones(n, bool), times(n))
    assert down["hand_vertical_velocity_mean"] > 0 > up["hand_vertical_velocity_mean"]


def test_no_velocity_across_missing_frames() -> None:
    present = np.array([True, False, True])
    result = hand_motion_features(np.array([0.1, 0.0, 0.9]), np.zeros(3), present, times(3))
    assert result["hand_index_speed_max"] == 0.0  # no two consecutive present frames


def test_pinch_events_and_duration() -> None:
    #                 open open closed closed open closed  (absent but "closed")
    distance = np.array([0.8, 0.7, 0.1, 0.1, 0.9, 0.1, 0.0])
    present = np.array([True] * 6 + [False])
    result = pinch_features(distance, present, threshold=0.35, name="index")
    assert result["hand_pinch_index_duration"] == 3   # absent frame is not a pinch
    assert result["hand_pinch_index_events"] == 2


# ----------------------------------------------------------------------
# Head oscillation
# ----------------------------------------------------------------------


def test_moving_average() -> None:
    assert moving_average(np.array([0.0, 3.0, 6.0, 9.0]), 3).tolist() == [3.0, 6.0]
    assert moving_average(np.array([1.0, 2.0]), 5).tolist() == [1.0, 2.0]  # too short: unchanged


def test_head_shake_scores_higher_than_still_head() -> None:
    rng = np.random.default_rng(0)
    n = 30
    present = np.ones(n, dtype=bool)
    shake = 14 * np.sin(2 * np.pi * 2.5 * times(n))
    still = rng.normal(0, 0.8, size=n)            # ~1 degree of detector jitter
    smoothing = SETTINGS["head_motion_smoothing_frames"]
    min_speed = SETTINGS["head_motion_min_speed_deg_s"]
    shake_score = oscillation_score(shake, present, times(n), min_speed, smoothing)
    still_score = oscillation_score(still, present, times(n), min_speed, smoothing)
    assert shake_score > 10 * max(still_score, 0.1)


def test_one_way_head_turn_is_not_a_shake() -> None:
    n = 30
    turn = np.linspace(0, 30, n)                  # turning once, no reversal
    assert oscillation_score(turn, np.ones(n, bool), times(n), 20, 5) == 0.0


# ----------------------------------------------------------------------
# Gaze behaviour
# ----------------------------------------------------------------------


def test_gaze_zone_statistics() -> None:
    zone = np.array([4, 4, 4, 2, 2, 4, -1, 4])
    valid = np.array([True] * 7 + [False])
    result = gaze_behaviour_features(np.full(8, 0.5), np.full(8, 0.5), zone, valid)
    # known zones among valid frames: 4 4 4 2 2 4  (the -1 is unknown)
    assert result["gaze_zone_mode"] == 4
    assert result["gaze_fixation_ratio"] == pytest.approx(4 / 6)
    assert result["gaze_zone_changes"] == 2
    assert result["gaze_dispersion"] == 0.0


def test_gaze_without_calibration_has_unknown_zone() -> None:
    result = gaze_behaviour_features(np.zeros(5), np.zeros(5), np.full(5, -1), np.ones(5, bool))
    assert result["gaze_zone_mode"] == -1
    assert result["gaze_fixation_ratio"] == 0.0


# ----------------------------------------------------------------------
# Labels and whole sessions
# ----------------------------------------------------------------------


def make_frames(phases: list[tuple[str, int, str, int]]) -> pd.DataFrame:
    """Build a per-frame table: phases = [(phase, n_frames, intent, trial), ...]."""
    rows = []
    for phase, count, intent, trial in phases:
        for _ in range(count):
            index = len(rows)
            row = {name: 0.0 for name in frame_feature_names()}
            row["hand_present"] = row["face_present"] = row["gaze_valid"] = 1.0
            row["gaze_zone"] = 4.0
            row.update({
                "meta_participant": "P01", "meta_session": "S1", "meta_session_type": "trials",
                "meta_trial": trial, "meta_step": -1, "meta_task": "", "meta_frame": index,
                "meta_timestamp_ms": index * 33, "meta_phase": phase, "meta_intent": intent,
                "meta_target_zone": 4, "meta_glasses": False, "meta_synthetic": True,
            })
            rows.append(row)
    return pd.DataFrame(rows)


def test_label_mostly_active_window() -> None:
    frames = make_frames([("active", 25, "move", 0), ("rest", 5, "move", 0)])
    label = label_window(frames, 0.7)
    assert label["meta_intent"] == "move"
    assert label["meta_active_ratio"] == pytest.approx(25 / 30)


def test_window_split_between_two_trials_is_discarded() -> None:
    frames = make_frames([("active", 15, "move", 0), ("active", 15, "cancel", 1)])
    assert label_window(frames, 0.7) is None


def test_window_without_active_frames_is_discarded() -> None:
    assert label_window(make_frames([("ready", 30, "move", 0)]), 0.7) is None


def test_session_windows_output() -> None:
    frames = make_frames([
        ("ready", 45, "move", 0), ("active", 90, "move", 0), ("rest", 30, "move", 0),
        ("ready", 45, "cancel", 1), ("active", 90, "cancel", 1), ("rest", 30, "cancel", 1),
    ])
    windows = session_windows(frames, SETTINGS)
    assert list(windows.columns) == WINDOW_META_COLUMNS + window_feature_names()
    assert set(windows["meta_intent"]) == {"move", "cancel"}
    assert (windows["meta_active_ratio"] >= SETTINGS["min_active_ratio"]).all()
    # Each 90-frame active period yields the same number of windows.
    counts = windows["meta_intent"].value_counts()
    assert counts["move"] == counts["cancel"] > 0
    assert np.isfinite(windows[window_feature_names()].to_numpy(dtype=float)).all()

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
    oscillation_score,
    pinch_features,
    resample_runs,
    session_windows,
    window_bounds,
    window_feature_names,
)

SETTINGS = load_config()["windows"]
FPS = 30
STEP, GAP = SETTINGS["motion_sample_seconds"], SETTINGS["motion_max_gap_seconds"]


def times(n: int) -> np.ndarray:
    return np.arange(n) / FPS


# ----------------------------------------------------------------------
# Names and window positions
# ----------------------------------------------------------------------


def test_window_feature_names_unique_and_prefixed() -> None:
    names = window_feature_names()
    assert len(names) == len(set(names))
    assert all(name.startswith(MODALITY_PREFIXES) for name in names)


def test_windows_cover_the_same_time_at_any_frame_rate() -> None:
    fast = np.arange(0, 3000, 1000 / 30)        # 3 s at 30 fps
    slow = np.arange(0, 3000, 1000 / 15)        # 3 s at 15 fps
    fast_bounds = window_bounds(fast, 1.0, 0.5, min_frames=5)
    slow_bounds = window_bounds(slow, 1.0, 0.5, min_frames=5)
    assert len(fast_bounds) == len(slow_bounds) == 5   # starts at 0, 0.5, 1.0, 1.5, 2.0 s
    assert fast_bounds[0] == (0, 30)                   # 1 s = 30 frames at 30 fps
    assert slow_bounds[0] == (0, 15)                   # 1 s = 15 frames at 15 fps


def test_window_bounds_skip_stalled_windows() -> None:
    times = np.array([0, 33, 66, 100, 900, 933, 966, 1000, 1033, 1066])  # a 0.8 s gap
    assert window_bounds(times, 0.5, 0.5, min_frames=4) == [(0, 4)]   # 2nd window has 2 frames
    assert window_bounds(np.array([0, 33]), 1.0, 0.5, min_frames=1) == []  # too short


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
    result = hand_motion_features(x, y, present, times(n), STEP, GAP)
    assert result["hand_index_speed_mean"] == pytest.approx(0.3)
    assert result["hand_path_length"] == pytest.approx(0.3)   # moved for exactly 1 s
    assert result["hand_move_dir_x"] == pytest.approx(1.0)
    assert result["hand_move_dir_y"] == pytest.approx(0.0)
    assert result["hand_index_accel_mean"] == pytest.approx(0.0, abs=1e-6)


def test_vertical_velocity_sign_gives_scroll_direction() -> None:
    n = 31
    down = hand_motion_features(np.full(n, 0.5), 0.3 + 0.2 * times(n), np.ones(n, bool), times(n), STEP, GAP)
    up = hand_motion_features(np.full(n, 0.5), 0.7 - 0.2 * times(n), np.ones(n, bool), times(n), STEP, GAP)
    assert down["hand_vertical_velocity_mean"] > 0 > up["hand_vertical_velocity_mean"]


def test_no_motion_invented_across_a_detection_gap() -> None:
    # Hand seen for 0.3 s at x=0.1, lost for 0.5 s, then seen again at x=0.9.
    frame_times = np.concatenate([np.arange(0, 0.3, 1 / FPS), np.arange(0.8, 1.1, 1 / FPS)])
    x = np.where(frame_times < 0.5, 0.1, 0.9)
    result = hand_motion_features(x, np.zeros(len(x)), np.ones(len(x), bool), frame_times, STEP, GAP)
    assert result["hand_index_speed_max"] == 0.0  # the jump across the gap is not "speed"


def test_jitter_does_not_look_faster_at_higher_frame_rates() -> None:
    """Same still hand + same detector jitter, recorded at 30 and 15 fps."""
    rng = np.random.default_rng(0)
    speeds = {}
    for fps in (30, 15):
        frame_times = np.arange(0, 10, 1 / fps)            # 10 s of a still hand
        x = 0.5 + rng.normal(0, 0.004, len(frame_times))   # jitter only
        y = 0.5 + rng.normal(0, 0.004, len(frame_times))
        result = hand_motion_features(x, y, np.ones(len(x), bool), frame_times, STEP, GAP)
        speeds[fps] = result["hand_index_speed_mean"]
    assert speeds[30] == pytest.approx(speeds[15], rel=0.15)


def test_resample_runs_uses_a_fixed_clock() -> None:
    frame_times = np.arange(0, 1.0, 1 / FPS)              # 30 frames in 1 s
    runs = resample_runs(frame_times, frame_times, np.ones(30, bool), 0.1, 0.25)
    assert len(runs) == 1
    picked_times, _ = runs[0]
    np.testing.assert_allclose(np.diff(picked_times), 0.1, atol=1 / FPS)  # ~every 0.1 s
    assert len(picked_times) == 10


def test_pinch_events_and_duration() -> None:
    #                 open open closed closed open closed  (absent but "closed")
    distance = np.array([0.8, 0.7, 0.1, 0.1, 0.9, 0.1, 0.0])
    present = np.array([True] * 6 + [False])
    result = pinch_features(distance, present, times(7), threshold=0.35, name="index")
    # 3 closed frames x 1/30 s each (the absent frame is not a pinch)
    assert result["hand_pinch_index_duration"] == pytest.approx(3 / FPS)
    assert result["hand_pinch_index_events"] == 2


# ----------------------------------------------------------------------
# Head oscillation
# ----------------------------------------------------------------------


def test_head_shake_scores_higher_than_still_head() -> None:
    rng = np.random.default_rng(0)
    n = 30
    present = np.ones(n, dtype=bool)
    shake = 14 * np.sin(2 * np.pi * 2.5 * times(n))
    still = rng.normal(0, 0.8, size=n)            # ~1 degree of detector jitter
    min_speed = SETTINGS["head_motion_min_speed_deg_s"]
    shake_score = oscillation_score(shake, present, times(n), min_speed, STEP, GAP)
    still_score = oscillation_score(still, present, times(n), min_speed, STEP, GAP)
    assert shake_score > 10 * max(still_score, 0.1)


def test_one_way_head_turn_is_not_a_shake() -> None:
    n = 30
    turn = np.linspace(0, 30, n)                  # turning once, no reversal
    assert oscillation_score(turn, np.ones(n, bool), times(n), 20, STEP, GAP) == 0.0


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


def test_pinch_duration_is_in_seconds_at_any_frame_rate() -> None:
    """Holding a pinch for 0.4 s gives 0.4 s, whether recorded at 30 or 15 fps."""
    for fps in (30, 15):
        n = fps  # one second of frames
        frame_times = np.arange(n) / fps
        distance = np.where(frame_times < 0.399, 0.1, 0.9)  # held for 0.4 s
        result = pinch_features(distance, np.ones(n, bool), frame_times, 0.35, "index")
        assert result["hand_pinch_index_duration"] == pytest.approx(0.4)


def test_tracking_flicker_is_not_a_pinch_event() -> None:
    """Hand lost, then found again with fingers already close: not a click."""
    #                  open  lost  closed closed lost  closed
    distance = np.array([0.8, 0.0, 0.1, 0.1, 0.0, 0.1])
    present = np.array([True, False, True, True, False, True])
    result = pinch_features(distance, present, times(6), threshold=0.35, name="index")
    assert result["hand_pinch_index_events"] == 0
    # A real pinch (open -> closed, both frames with a hand) still counts.
    real = pinch_features(np.array([0.8, 0.1]), np.array([True, True]), times(2), 0.35, "index")
    assert real["hand_pinch_index_events"] == 1

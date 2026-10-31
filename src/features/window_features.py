"""Turn a sequence of per-frame features into per-WINDOW features.

Why windows?
------------
A single frame is a snapshot. Many intents are defined by *change over time*:

* ``left_click`` = a pinch that closes and quickly opens again,
* ``drag``       = a pinch that stays closed while the hand moves,
* ``cancel``     = the head turning left-right-left (a shake),
* ``confused``   = the eyes jumping between screen zones.

So we slide a window of ~1 second (30 frames) over the recording, moving
it forward 5 frames at a time ("stride"). Each window becomes ONE sample
for the classifier, described by:

1. **Summary statistics** of every per-frame feature over the window:
   mean, std (how much it varies), min, max, and last - first (overall
   change). This is a standard way to turn a variable-length time series
   into a fixed-length feature vector.
2. **Hand-crafted temporal features** that capture specific motion
   patterns: fingertip speed, number of pinch events, head-shake score,
   gaze dispersion, ...

Missing frames
--------------
When the hand is not detected, its per-frame features are 0. Averaging
those zeros with real values would produce nonsense (a "half-present"
hand). So statistics of ``hand_*`` features use only frames with
``hand_present = 1``; likewise ``face_*`` uses ``face_present`` and
``gaze_*`` uses ``gaze_valid``. How often each modality was present is
kept as its own feature (``hand_present_ratio`` etc.).

Labels
------
A window gets a label only if at least ``min_active_ratio`` (70%) of its
frames belong to the *active* period of ONE trial (or one step of a
sequence task). Windows that mostly cover the "get ready" countdown, the
rest period, or a boundary between two different intents are discarded,
because their label would be ambiguous.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.frame_features import frame_feature_names

# Per-frame columns NOT summarized with mean/std/min/max/delta:
# flags become "*_ratio" features, and the zone is a category (zone 3 is
# not "more" than zone 2), so it gets mode/changes instead of a mean.
NON_STAT_COLUMNS = {"hand_present", "face_present", "gaze_valid", "gaze_calibrated", "gaze_zone"}

# Which flag tells us a modality's per-frame values are real.
VALIDITY_FLAG = {"hand_": "hand_present", "face_": "face_present", "gaze_": "gaze_valid"}

STATISTICS = ("mean", "std", "min", "max", "delta")

# Metadata copied from frames to windows.
WINDOW_META_COLUMNS = [
    "meta_participant", "meta_session", "meta_session_type", "meta_trial",
    "meta_step", "meta_task", "meta_intent", "meta_target_zone",
    "meta_start_frame", "meta_end_frame", "meta_active_ratio",
    "meta_glasses", "meta_synthetic",
]

UNKNOWN_ZONE = -1


# ----------------------------------------------------------------------
# Names
# ----------------------------------------------------------------------


def stat_source_columns() -> list[str]:
    """Per-frame features that get the five summary statistics."""
    return [name for name in frame_feature_names() if name not in NON_STAT_COLUMNS]


def temporal_feature_names() -> list[str]:
    """Names of the hand-crafted temporal features."""
    return [
        "hand_index_speed_mean", "hand_index_speed_max", "hand_index_accel_mean",
        "hand_path_length", "hand_move_dir_x", "hand_move_dir_y",
        "hand_vertical_velocity_mean",
        "hand_pinch_index_duration", "hand_pinch_index_events",
        "hand_pinch_middle_duration", "hand_pinch_middle_events",
        "face_head_nod_score", "face_head_shake_score",
        "gaze_dispersion", "gaze_fixation_ratio", "gaze_zone_changes", "gaze_zone_mode",
        "hand_present_ratio", "face_present_ratio", "gaze_valid_ratio",
    ]


def window_feature_names() -> list[str]:
    """All window feature names, in a fixed order."""
    names = [f"{column}_{stat}" for column in stat_source_columns() for stat in STATISTICS]
    return names + temporal_feature_names()


def validity_flag_for(column: str) -> str:
    for prefix, flag in VALIDITY_FLAG.items():
        if column.startswith(prefix):
            return flag
    raise ValueError(f"Column {column} has no modality prefix.")


# ----------------------------------------------------------------------
# 1. Summary statistics over valid frames only
# ----------------------------------------------------------------------


def masked_statistics(values: np.ndarray, valid: np.ndarray) -> dict[str, np.ndarray]:
    """Mean, std, min, max and last-first of each column, using only valid rows.

    Args:
        values: Shape (n_frames, n_columns).
        valid: Shape (n_frames,), True where the frame's values are real.

    Returns:
        One array of length n_columns per statistic. If no frame is valid,
        everything is 0 (the matching ``*_present_ratio`` will be 0 too).
    """
    n_columns = values.shape[1]
    good = values[valid]
    if len(good) == 0:
        zeros = np.zeros(n_columns)
        return {stat: zeros for stat in STATISTICS}
    return {
        "mean": good.mean(axis=0),
        "std": good.std(axis=0),
        "min": good.min(axis=0),
        "max": good.max(axis=0),
        "delta": good[-1] - good[0],
    }


def summary_statistics(frames: pd.DataFrame) -> dict[str, float]:
    """Summary statistics for every stat column, grouped by modality."""
    features: dict[str, float] = {}
    columns = stat_source_columns()
    for prefix, flag in VALIDITY_FLAG.items():
        group = [column for column in columns if column.startswith(prefix)]
        values = frames[group].to_numpy(dtype=np.float64)
        valid = frames[flag].to_numpy() > 0.5
        stats = masked_statistics(values, valid)
        for stat in STATISTICS:
            for column, value in zip(group, stats[stat]):
                features[f"{column}_{stat}"] = float(value)
    return features


# ----------------------------------------------------------------------
# 2. Hand motion
# ----------------------------------------------------------------------


def hand_motion_features(
    tip_x: np.ndarray, tip_y: np.ndarray, present: np.ndarray, times_s: np.ndarray
) -> dict[str, float]:
    """Speed, acceleration, path length and direction of the index fingertip.

    Positions are image coordinates (0..1, x towards the user's right,
    y downwards). Velocity is computed only between two *consecutive*
    frames where the hand was present, and divided by the real time
    between them (frames are not always exactly 1/30 s apart).
    """
    features = {
        "hand_index_speed_mean": 0.0, "hand_index_speed_max": 0.0,
        "hand_index_accel_mean": 0.0, "hand_path_length": 0.0,
        "hand_move_dir_x": 0.0, "hand_move_dir_y": 0.0,
        "hand_vertical_velocity_mean": 0.0,
    }
    both_present = present[1:] & present[:-1]
    dt = np.diff(times_s)
    usable = both_present & (dt > 0)
    if not usable.any():
        return features

    dx = np.diff(tip_x)[usable]
    dy = np.diff(tip_y)[usable]
    step_time = dt[usable]
    step_length = np.hypot(dx, dy)
    speed = step_length / step_time

    features["hand_index_speed_mean"] = float(speed.mean())
    features["hand_index_speed_max"] = float(speed.max())
    features["hand_path_length"] = float(step_length.sum())
    # Positive = moving down (image y grows downwards) -> scroll direction.
    features["hand_vertical_velocity_mean"] = float((dy / step_time).mean())

    if len(speed) > 1:
        features["hand_index_accel_mean"] = float(
            np.abs(np.diff(speed)).mean() / step_time.mean()
        )

    # Net movement direction as a unit vector (first -> last present frame).
    present_x, present_y = tip_x[present], tip_y[present]
    net = np.array([present_x[-1] - present_x[0], present_y[-1] - present_y[0]])
    length = np.linalg.norm(net)
    if length > 0:
        features["hand_move_dir_x"] = float(net[0] / length)
        features["hand_move_dir_y"] = float(net[1] / length)
    return features


def pinch_features(
    distance: np.ndarray, present: np.ndarray, threshold: float, name: str
) -> dict[str, float]:
    """How long and how often a pinch was closed in the window.

    * ``duration``: number of frames with the fingers closer than ``threshold``.
      A click has a short duration, a drag a long one.
    * ``events``: number of *closing* moments (open -> closed). One click = 1.

    Frames without a hand count as "not pinching".
    """
    closed = present & (distance < threshold)
    closing = (~closed[:-1]) & closed[1:]
    return {
        f"hand_pinch_{name}_duration": float(closed.sum()),
        f"hand_pinch_{name}_events": float(closing.sum()),
    }


# ----------------------------------------------------------------------
# 3. Head oscillation (nod / shake)
# ----------------------------------------------------------------------


def moving_average(values: np.ndarray, length: int) -> np.ndarray:
    """Smooth a signal by averaging each point with its neighbours.

    Landmark-based angles jitter by about a degree from frame to frame.
    Differences between frames (velocities) amplify that jitter a lot, so
    we low-pass filter the signal first. ``mode="valid"`` drops the ends
    where the full averaging window does not fit.
    """
    if length <= 1 or len(values) < length:
        return values
    kernel = np.ones(length) / length
    return np.convolve(values, kernel, mode="valid")


def oscillation_score(
    angle_deg: np.ndarray, present: np.ndarray, times_s: np.ndarray,
    min_speed: float, smoothing: int = 1,
) -> float:
    """Score for a back-and-forth head movement (nod or shake).

    A shake is a LARGE movement that changes direction OFTEN. So the score
    multiplies:

    * the standard deviation of the angle (how large the movement is), and
    * the number of direction reversals of the angular velocity.

    The angle is smoothed first, and only velocities faster than
    ``min_speed`` (deg/s) count, so tiny jitter does not produce fake
    reversals. A still head scores near 0.
    """
    angle, times = angle_deg[present], times_s[present]
    if len(angle) < 3:
        return 0.0
    angle = moving_average(angle, smoothing)
    times = moving_average(times, smoothing)
    if len(angle) < 3:
        return 0.0
    dt = np.diff(times)
    dt[dt <= 0] = np.nan
    velocity = np.diff(angle) / dt
    fast = velocity[np.abs(np.nan_to_num(velocity)) > min_speed]
    if len(fast) < 2:
        return 0.0
    reversals = int(np.sum(np.sign(fast[1:]) != np.sign(fast[:-1])))
    return float(np.std(angle) * reversals)


# ----------------------------------------------------------------------
# 4. Gaze behaviour
# ----------------------------------------------------------------------


def gaze_behaviour_features(
    gaze_h: np.ndarray, gaze_v: np.ndarray, zone: np.ndarray, valid: np.ndarray
) -> dict[str, float]:
    """How steady or wandering the eyes are.

    * ``gaze_dispersion``: spread of the gaze ratios (sqrt of the summed
      variances). Fixating = small, searching = large. Uses the raw
      ratios, so it works even before calibration.
    * ``gaze_fixation_ratio``: share of frames in the most common zone.
    * ``gaze_zone_changes``: how often the zone switched.
    * ``gaze_zone_mode``: the most common zone (-1 = unknown).
    Zone features need a calibration; without one they stay 0 / -1.
    """
    features = {
        "gaze_dispersion": 0.0, "gaze_fixation_ratio": 0.0,
        "gaze_zone_changes": 0.0, "gaze_zone_mode": float(UNKNOWN_ZONE),
    }
    if valid.sum() >= 2:
        features["gaze_dispersion"] = float(
            np.sqrt(np.var(gaze_h[valid]) + np.var(gaze_v[valid]))
        )

    known = zone[valid & (zone >= 0)].astype(int)
    if len(known) > 0:
        counts = np.bincount(known)
        features["gaze_zone_mode"] = float(np.argmax(counts))
        features["gaze_fixation_ratio"] = float(counts.max() / len(known))
        features["gaze_zone_changes"] = float(np.sum(known[1:] != known[:-1]))
    return features


# ----------------------------------------------------------------------
# Putting it together for one window
# ----------------------------------------------------------------------


def compute_window_features(frames: pd.DataFrame, settings: dict[str, Any]) -> dict[str, float]:
    """All window features for one window of per-frame rows.

    Args:
        frames: The window's rows (per-frame features + ``meta_timestamp_ms``),
            in time order.
        settings: The ``windows`` section of config.yaml.
    """
    times_s = frames["meta_timestamp_ms"].to_numpy(dtype=np.float64) / 1000.0
    hand_present = frames["hand_present"].to_numpy() > 0.5
    face_present = frames["face_present"].to_numpy() > 0.5
    gaze_valid = frames["gaze_valid"].to_numpy() > 0.5

    features = summary_statistics(frames)
    features.update(
        hand_motion_features(
            frames["hand_index_tip_x"].to_numpy(dtype=np.float64),
            frames["hand_index_tip_y"].to_numpy(dtype=np.float64),
            hand_present,
            times_s,
        )
    )
    threshold = settings["pinch_threshold"]
    for finger in ("index", "middle"):
        features.update(
            pinch_features(
                frames[f"hand_pinch_{finger}"].to_numpy(dtype=np.float64),
                hand_present, threshold, finger,
            )
        )

    min_speed = settings["head_motion_min_speed_deg_s"]
    smoothing = settings["head_motion_smoothing_frames"]
    features["face_head_nod_score"] = oscillation_score(
        frames["face_pitch"].to_numpy(dtype=np.float64), face_present, times_s, min_speed, smoothing
    )
    features["face_head_shake_score"] = oscillation_score(
        frames["face_yaw"].to_numpy(dtype=np.float64), face_present, times_s, min_speed, smoothing
    )

    features.update(
        gaze_behaviour_features(
            frames["gaze_h"].to_numpy(dtype=np.float64),
            frames["gaze_v"].to_numpy(dtype=np.float64),
            frames["gaze_zone"].to_numpy(dtype=np.float64),
            gaze_valid,
        )
    )
    features["hand_present_ratio"] = float(hand_present.mean())
    features["face_present_ratio"] = float(face_present.mean())
    features["gaze_valid_ratio"] = float(gaze_valid.mean())
    return features


# ----------------------------------------------------------------------
# Sliding windows and labels
# ----------------------------------------------------------------------


def window_starts(n_frames: int, size: int, stride: int) -> list[int]:
    """Start positions of all complete windows: 0, stride, 2*stride, ..."""
    if n_frames < size:
        return []
    return list(range(0, n_frames - size + 1, stride))


def label_window(frames: pd.DataFrame, min_active_ratio: float) -> dict[str, Any] | None:
    """Decide the window's label, or ``None`` if it is ambiguous.

    The "segment" of a frame is its (trial, step) pair: one single-intent
    trial, or one step of a sequence task. We find the segment that owns
    the most *active* frames; if it covers at least ``min_active_ratio``
    of the window, its intent becomes the label.
    """
    active = frames[frames["meta_phase"] == "active"]
    if active.empty:
        return None
    segment_sizes = active.groupby(["meta_trial", "meta_step"]).size()
    (trial, step), count = segment_sizes.idxmax(), int(segment_sizes.max())
    ratio = count / len(frames)
    if ratio < min_active_ratio:
        return None

    segment = active[(active["meta_trial"] == trial) & (active["meta_step"] == step)]
    first = segment.iloc[0]
    return {
        "meta_trial": int(trial),
        "meta_step": int(step),
        "meta_task": first["meta_task"],
        "meta_intent": first["meta_intent"],
        "meta_target_zone": int(first["meta_target_zone"]),
        "meta_active_ratio": float(ratio),
    }


def session_windows(frames: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    """Slide windows over one session's per-frame table and keep the labeled ones.

    Args:
        frames: Per-frame features + meta columns of ONE session, sorted by frame.
        settings: The ``windows`` section of config.yaml.

    Returns:
        One row per labeled window: meta columns first, then features.
    """
    size, stride = settings["size_frames"], settings["stride_frames"]
    rows = []
    for start in window_starts(len(frames), size, stride):
        window = frames.iloc[start:start + size]
        label = label_window(window, settings["min_active_ratio"])
        if label is None:
            continue
        first = window.iloc[0]
        meta = {
            "meta_participant": first["meta_participant"],
            "meta_session": first["meta_session"],
            "meta_session_type": first["meta_session_type"],
            "meta_start_frame": int(first["meta_frame"]),
            "meta_end_frame": int(window.iloc[-1]["meta_frame"]),
            "meta_glasses": bool(first["meta_glasses"]),
            "meta_synthetic": bool(first["meta_synthetic"]),
            **label,
        }
        rows.append({**meta, **compute_window_features(window, settings)})

    columns = WINDOW_META_COLUMNS + window_feature_names()
    return pd.DataFrame(rows, columns=columns)

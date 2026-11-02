"""Turn a sequence of per-frame features into per-WINDOW features.

Why windows?
------------
A single frame is a snapshot. Many intents are defined by *change over time*:

* ``left_click`` = a pinch that closes and quickly opens again,
* ``drag``       = a pinch that stays closed while the hand moves,
* ``cancel``     = the head turning left-right-left (a shake),
* ``confused``   = the eyes jumping between screen zones.

So we slide a window of 1 second over the recording, moving it forward
~1/6 second at a time ("stride"). Windows are measured in TIME, not in
frames: the camera rate drops (e.g. from 30 to 15 frames per second)
whenever MediaPipe has to search for a lost hand, and a frame-based
window would then cover twice as much time. Each window becomes ONE sample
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


def resample_runs(
    times_s: np.ndarray, values: np.ndarray, valid: np.ndarray,
    step_s: float, max_gap_s: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Sample a signal on a fixed clock: about one frame every ``step_s`` seconds.

    Why: detector jitter is roughly the same on every frame. Measured
    between neighbouring frames, that jitter divided by a tiny time step
    looks like fast motion, and how fast depends on the frame rate (at
    30 fps the step is half as long as at 15 fps, so jitter looks twice as
    fast). Instead, for each tick of a 0.1 s clock we pick the real frame
    closest to that tick. Every picked frame carries the same amount of
    jitter at any frame rate, and the time between picks is always ~0.1 s.
    (Interpolating between frames would average their jitter, which
    happens more at some frame rates than others, so we avoid it.)

    Valid frames are split into separate *runs* wherever there is a gap
    longer than ``max_gap_s`` (e.g. the hand left the frame); motion is
    never measured across such a gap.

    Args:
        values: Shape (n,) or (n, d).
    Returns:
        One ``(times, values)`` pair per run; values have shape (m, d).
    """
    times, signal = times_s[valid], np.asarray(values, dtype=np.float64)[valid]
    if signal.ndim == 1:
        signal = signal[:, None]
    if len(times) < 2:
        return []
    breaks = np.where(np.diff(times) > max_gap_s)[0] + 1
    runs = []
    for run_times, run_values in zip(np.split(times, breaks), np.split(signal, breaks)):
        if len(run_times) < 2 or run_times[-1] - run_times[0] < step_s:
            continue
        ticks = np.arange(run_times[0], run_times[-1] + 1e-9, step_s)
        nearest = np.abs(run_times[None, :] - ticks[:, None]).argmin(axis=1)
        nearest = np.unique(nearest)          # never pick the same frame twice
        if len(nearest) >= 2:
            runs.append((run_times[nearest], run_values[nearest]))
    return runs


def hand_motion_features(
    tip_x: np.ndarray, tip_y: np.ndarray, present: np.ndarray, times_s: np.ndarray,
    step_s: float, max_gap_s: float,
) -> dict[str, float]:
    """Speed, acceleration, path length and direction of the index fingertip.

    Positions are image coordinates (0..1, x towards the user's right,
    y downwards). Motion is measured on the fixed clock of
    :func:`resample_runs`, so the values mean the same at any frame rate.
    """
    features = {
        "hand_index_speed_mean": 0.0, "hand_index_speed_max": 0.0,
        "hand_index_accel_mean": 0.0, "hand_path_length": 0.0,
        "hand_move_dir_x": 0.0, "hand_move_dir_y": 0.0,
        "hand_vertical_velocity_mean": 0.0,
    }
    runs = resample_runs(times_s, np.column_stack([tip_x, tip_y]), present, step_s, max_gap_s)
    if not runs:
        return features

    # Displacement and real time between consecutive picked frames, per run.
    moves = [np.diff(points, axis=0) for _, points in runs]
    gaps = [np.diff(times) for times, _ in runs]
    speeds = [np.hypot(m[:, 0], m[:, 1]) / g for m, g in zip(moves, gaps)]

    all_moves, all_gaps, all_speeds = np.vstack(moves), np.concatenate(gaps), np.concatenate(speeds)
    features["hand_index_speed_mean"] = float(all_speeds.mean())
    features["hand_index_speed_max"] = float(all_speeds.max())
    features["hand_path_length"] = float(np.hypot(all_moves[:, 0], all_moves[:, 1]).sum())
    # Positive = moving down (image y grows downwards) -> scroll direction.
    features["hand_vertical_velocity_mean"] = float((all_moves[:, 1] / all_gaps).mean())

    accelerations = [np.abs(np.diff(v)) / g[1:] for v, g in zip(speeds, gaps) if len(v) >= 2]
    if accelerations:
        features["hand_index_accel_mean"] = float(np.concatenate(accelerations).mean())

    # Net movement direction as a unit vector (first -> last present frame).
    present_x, present_y = tip_x[present], tip_y[present]
    net = np.array([present_x[-1] - present_x[0], present_y[-1] - present_y[0]])
    length = np.linalg.norm(net)
    if length > 0:
        features["hand_move_dir_x"] = float(net[0] / length)
        features["hand_move_dir_y"] = float(net[1] / length)
    return features


def frame_durations(times_s: np.ndarray) -> np.ndarray:
    """How long each frame 'lasts': the time until the next frame.

    The last frame gets the typical (median) frame duration. Summing these
    over selected frames gives a duration in SECONDS, which stays correct
    when the frame rate changes.
    """
    if len(times_s) < 2:
        return np.zeros(len(times_s))
    gaps = np.diff(times_s)
    return np.append(gaps, np.median(gaps))


def pinch_features(
    distance: np.ndarray, present: np.ndarray, times_s: np.ndarray,
    threshold: float, name: str,
) -> dict[str, float]:
    """How long and how often a pinch was closed in the window.

    * ``duration``: SECONDS with the fingers closer than ``threshold``.
      A click has a short duration, a drag a long one. Measured in seconds
      (not frames) so it means the same at 15 or 30 frames per second.
    * ``events``: number of *closing* moments (open -> closed). One click = 1.
      Only counted between two consecutive frames that BOTH have a hand:
      when tracking flickers (hand lost, then found again with the fingers
      close together), the reappearance is not a real pinch.

    Frames without a hand count as "not pinching".
    """
    closed = present & (distance < threshold)
    seen_open = present & ~closed
    closing = seen_open[:-1] & closed[1:]
    return {
        f"hand_pinch_{name}_duration": float(frame_durations(times_s)[closed].sum()),
        f"hand_pinch_{name}_events": float(closing.sum()),
    }


# ----------------------------------------------------------------------
# 3. Head oscillation (nod / shake)
# ----------------------------------------------------------------------


def oscillation_score(
    angle_deg: np.ndarray, present: np.ndarray, times_s: np.ndarray,
    min_speed: float, step_s: float, max_gap_s: float,
) -> float:
    """Score for a back-and-forth head movement (nod or shake).

    A shake is a LARGE movement that changes direction OFTEN. So the score
    multiplies:

    * the standard deviation of the angle (how large the movement is), and
    * the number of direction reversals of the angular velocity.

    Velocity is measured on the fixed clock of :func:`resample_runs`
    (every ``step_s`` seconds), and only velocities faster than
    ``min_speed`` (deg/s) count, so detector jitter does not produce fake
    reversals. A still head scores near 0.
    """
    angle = angle_deg[present]
    if len(angle) < 3:
        return 0.0
    reversals = 0
    for run_times, run_angles in resample_runs(times_s, angle_deg, present, step_s, max_gap_s):
        velocity = np.diff(run_angles[:, 0]) / np.diff(run_times)
        fast = velocity[np.abs(velocity) > min_speed]
        if len(fast) >= 2:
            reversals += int(np.sum(np.sign(fast[1:]) != np.sign(fast[:-1])))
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
    step, max_gap = settings["motion_sample_seconds"], settings["motion_max_gap_seconds"]
    features.update(
        hand_motion_features(
            frames["hand_index_tip_x"].to_numpy(dtype=np.float64),
            frames["hand_index_tip_y"].to_numpy(dtype=np.float64),
            hand_present,
            times_s,
            step,
            max_gap,
        )
    )
    threshold = settings["pinch_threshold"]
    for finger in ("index", "middle"):
        features.update(
            pinch_features(
                frames[f"hand_pinch_{finger}"].to_numpy(dtype=np.float64),
                hand_present, times_s, threshold, finger,
            )
        )

    min_speed = settings["head_motion_min_speed_deg_s"]
    features["face_head_nod_score"] = oscillation_score(
        frames["face_pitch"].to_numpy(dtype=np.float64), face_present, times_s, min_speed, step, max_gap
    )
    features["face_head_shake_score"] = oscillation_score(
        frames["face_yaw"].to_numpy(dtype=np.float64), face_present, times_s, min_speed, step, max_gap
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


def window_bounds(
    timestamps_ms: np.ndarray, size_s: float, stride_s: float, min_frames: int
) -> list[tuple[int, int]]:
    """Row ranges ``(start, end)`` of time-based windows over one session.

    Window k covers the time span ``[t0 + k*stride, t0 + k*stride + size)``.
    Every frame whose timestamp falls inside belongs to the window, so a
    window always spans the same TIME, but holds fewer frames when the
    frame rate drops. Windows with fewer than ``min_frames`` frames (the
    camera or detector stalled) are skipped. ``end`` is exclusive.
    """
    times = np.asarray(timestamps_ms, dtype=np.float64)
    if len(times) == 0:
        return []
    size_ms, stride_ms = size_s * 1000.0, stride_s * 1000.0
    # The recording ends one frame AFTER the last timestamp (that frame also
    # lasts one frame duration); +1 ms absorbs rounding of timestamps.
    first = times[0]
    end_of_recording = times[-1] + (np.median(np.diff(times)) if len(times) > 1 else 0.0)
    bounds = []
    k = 0
    while first + k * stride_ms + size_ms <= end_of_recording + 1.0:
        start_time = first + k * stride_ms
        start = int(np.searchsorted(times, start_time, side="left"))
        end = int(np.searchsorted(times, start_time + size_ms, side="left"))
        if end - start >= min_frames:
            bounds.append((start, end))
        k += 1
    return bounds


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
    bounds = window_bounds(
        frames["meta_timestamp_ms"].to_numpy(),
        settings["size_seconds"], settings["stride_seconds"], settings["min_frames"],
    )
    rows = []
    for start, end in bounds:
        window = frames.iloc[start:end]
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

"""Detect quick pinches (taps) frame by frame, with per-person thresholds.

Why geometry and not the classifier for the click itself?
---------------------------------------------------------
The classifier looks at 1-second windows and is smoothed over ~0.5 s, so
it knows THAT the user is clicking but not WHEN. The thumb-to-fingertip
distance, measured on every frame, gives the exact moment, and which
finger touched the thumb tells left (index) from right (middle) click
directly. The classifier is still used, as a gate (see ``engine.py``).

Hysteresis
----------
With a single threshold, a distance hovering around it (0.249, 0.251,
0.248, ...) would count as many pinches. We use two thresholds: a pinch
starts below ``close`` and ends only above the higher ``open``. Values in
between keep the current state, so noise cannot create extra clicks.

Per-person thresholds
---------------------
Pinch distances depend on hand shape and on how each person pinches.
``calibrate_pinch.py`` measures one person's open hand, pointing hand and
pinches, and :func:`thresholds_from_samples` places the thresholds between
"pinched" and "not pinched" for that person.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

FINGERS = ("index", "middle")


@dataclass
class PinchThresholds:
    close: float
    open: float


@dataclass
class Tap:
    """One completed quick pinch (closed, then released)."""

    finger: str
    start_s: float
    end_s: float
    min_distance: float

    @property
    def duration(self) -> float:
        return self.end_s - self.start_s


def widen(thresholds: dict[str, PinchThresholds], min_hysteresis: float) -> dict[str, PinchThresholds]:
    """Push each open threshold up so it is at least ``min_hysteresis`` above close.

    With too narrow a band, the small jitter of a held pinch crosses both
    thresholds and one pinch counts as two.
    """
    return {finger: PinchThresholds(t.close, max(t.open, t.close + min_hysteresis))
            for finger, t in thresholds.items()}


class PinchDetector:
    """Open/closed state machine for one finger, emitting a ``Tap`` on a quick release."""

    def __init__(self, finger: str, thresholds: PinchThresholds, settings: dict[str, Any]) -> None:
        if thresholds.open <= thresholds.close:
            raise ValueError("The open threshold must be above the close threshold.")
        self.finger = finger
        self.thresholds = thresholds
        self.min_tap = settings["min_tap_seconds"]
        self.max_tap = settings["max_tap_seconds"]
        self.max_gap = settings["max_gap_seconds"]
        self.closed = False
        self.closed_at = 0.0
        self.min_distance = np.inf
        self.last_seen = -np.inf
        self.distance = np.nan   # latest distance, for the on-screen meter

    def reset(self) -> None:
        self.closed = False
        self.min_distance = np.inf

    def update(self, now_s: float, hand_present: bool, distance: float) -> Tap | None:
        if not hand_present:
            # Short tracking gaps are common during pinches: keep the state.
            if now_s - self.last_seen > self.max_gap:
                self.reset()
            self.distance = np.nan
            return None
        self.last_seen = now_s
        self.distance = distance

        if not self.closed:
            if distance < self.thresholds.close:
                self.closed, self.closed_at, self.min_distance = True, now_s, distance
            return None

        self.min_distance = min(self.min_distance, distance)
        if distance <= self.thresholds.open:
            return None                               # still closed (or in the hysteresis band)
        tap = Tap(self.finger, self.closed_at, now_s, self.min_distance)
        self.reset()
        if self.min_tap <= tap.duration <= self.max_tap:
            return tap
        return None                                   # too short (noise) or too long (a hold)


# ----------------------------------------------------------------------
# Per-person calibration
# ----------------------------------------------------------------------


def thresholds_from_samples(
    not_pinching: np.ndarray, pinching: np.ndarray, settings: dict[str, Any]
) -> PinchThresholds:
    """Place close/open thresholds between one person's pinched and relaxed distances.

    ``not_pinching`` comes from the open-hand and pointing phases. We use its
    5th percentile (the closest the fingers come WITHOUT pinching), because
    pointing with a tucked thumb can bring the thumb near the index finger.
    ``pinching`` uses its median.
    """
    not_pinching = np.asarray(not_pinching, dtype=float)
    pinching = np.asarray(pinching, dtype=float)
    if len(not_pinching) < 10 or len(pinching) < 10:
        raise ValueError("Too few frames with a visible hand. Keep your hand in the middle of the camera view.")
    relaxed = float(np.percentile(not_pinching, 5))
    closed = float(np.median(pinching))
    gap = relaxed - closed
    if gap < settings["min_gap"]:
        raise ValueError(
            f"Pinched ({closed:.2f}) and not pinched ({relaxed:.2f}) are too similar. "
            "Pinch firmly, keep other fingers relaxed, and face your palm to the camera."
        )
    return PinchThresholds(close=closed + settings["close_fraction"] * gap,
                           open=closed + settings["open_fraction"] * gap)


def default_thresholds(settings: dict[str, Any]) -> dict[str, PinchThresholds]:
    return {finger: PinchThresholds(settings["default_close"], settings["default_open"]) for finger in FINGERS}


def calibration_path(folder: Path, participant: str) -> Path:
    return Path(folder) / f"{participant}.json"


def save_thresholds(thresholds: dict[str, PinchThresholds], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({finger: asdict(t) for finger, t in thresholds.items()}, indent=2), encoding="utf-8")
    return path


def load_thresholds(path: Path) -> dict[str, PinchThresholds] | None:
    if not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {finger: PinchThresholds(**values) for finger, values in data.items()}

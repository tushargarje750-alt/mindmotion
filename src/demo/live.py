"""The real-time logic of the live demo, independent of camera and screen.

From frames to a stable on-screen answer
----------------------------------------
1. **Rolling window:** keep the per-frame features of the last 1 second
   (the same window length the models were trained on).
2. **Predict ~6 times per second** (every ``predict_every_seconds``, the
   same stride as in training): window features -> classifier ->
   probability of every intent.
3. **Smooth:** single predictions flicker (one odd window is enough). We
   show a new intent only when it wins a **majority vote** over the last
   N predictions AND its average confidence is high enough. This trades a
   little delay (~0.5 s) for a calm, trustworthy display.
4. **Next action:** whenever the displayed intent changes, it is added to
   an action history. The second-order Markov chain (Phase 7) gives
   P(next | previous, current); if a next-action classifier was trained,
   it is combined with the Markov prior using the current window features.

Pointer control (only with ``--control``)
-----------------------------------------
Acting on a wrong prediction is far worse than displaying it, so control
uses stricter rules than the display:

* a much higher confidence threshold,
* the intent must stay displayed for ``min_hold_seconds`` before acting,
* at most one click per intent "episode", and a cooldown between clicks,
* an open drag is always released when the intent changes (or on cancel).
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

from src.features.window_features import compute_window_features
from src.modeling.modality_comparison import predict_probabilities
from src.sequence.markov import START
from src.sequence.next_action import CURRENT_PREFIX, combine

UNKNOWN_ZONE = -1


def one_row(values: dict[str, float], columns: list[str]) -> pd.DataFrame:
    """A one-row table in the model's column order.

    Built from a NumPy array: creating a DataFrame from a dict of ~800 keys
    takes several milliseconds, which matters ~6 times per second.
    """
    data = np.array([[values.get(column, 0.0) for column in columns]], dtype=np.float64)
    return pd.DataFrame(data, columns=columns)


# ----------------------------------------------------------------------
# 1. Rolling window
# ----------------------------------------------------------------------


class LiveWindow:
    """Per-frame feature rows of the last ``size_seconds``."""

    def __init__(self, size_seconds: float, min_frames: int) -> None:
        self.size_ms = size_seconds * 1000.0
        self.min_frames = min_frames
        self.rows: deque[dict[str, float]] = deque()

    def add(self, timestamp_ms: float, row: dict[str, float]) -> None:
        self.rows.append({**row, "meta_timestamp_ms": float(timestamp_ms)})
        # Drop frames one window length old or older (1e-6 absorbs float rounding:
        # 30 steps of 1000/30 ms must count as exactly 1000 ms, as in training).
        while self.rows and timestamp_ms - self.rows[0]["meta_timestamp_ms"] >= self.size_ms - 1e-6:
            self.rows.popleft()

    def ready(self) -> bool:
        return len(self.rows) >= self.min_frames

    def features(self, settings: dict[str, Any]) -> dict[str, float]:
        """Window features of the current window (exactly as in training)."""
        return compute_window_features(pd.DataFrame(list(self.rows)), settings)


# ----------------------------------------------------------------------
# 2. Smoothing
# ----------------------------------------------------------------------


class IntentSmoother:
    """Majority vote over the last ``votes`` predictions, with a confidence threshold."""

    def __init__(self, votes: int, threshold: float) -> None:
        self.recent: deque[tuple[str, float]] = deque(maxlen=votes)
        self.votes = votes
        self.threshold = threshold
        self.displayed: str | None = None

    def add(self, label: str, confidence: float) -> tuple[str | None, float]:
        """Add one prediction; return (displayed intent, its average confidence)."""
        self.recent.append((label, confidence))
        winner, count = Counter(lab for lab, _ in self.recent).most_common(1)[0]
        winner_confidence = self.average_confidence(winner)
        if count > self.votes / 2 and winner_confidence >= self.threshold:
            self.displayed = winner
        return self.displayed, self.average_confidence(self.displayed)

    def average_confidence(self, label: str | None) -> float:
        values = [conf for lab, conf in self.recent if lab == label]
        return float(np.mean(values)) if values else 0.0


# ----------------------------------------------------------------------
# 3. Action history and next action
# ----------------------------------------------------------------------


class ActionHistory:
    """The last two DIFFERENT displayed intents (what the Markov chain needs)."""

    def __init__(self) -> None:
        self.previous: str = START
        self.current: str | None = None

    def push(self, intent: str | None) -> bool:
        """Record a displayed intent; returns True if it is a new action."""
        if intent is None or intent == self.current:
            return False
        if self.current is not None:
            self.previous = self.current
        self.current = intent
        return True


def next_action_probabilities(
    bundle: dict[str, Any], history: ActionHistory, window_features: dict[str, float] | None,
    weight: float,
) -> np.ndarray | None:
    """P(next action) over ``bundle['states']``, or None if no sequence model was trained."""
    markov = bundle.get("markov")
    if markov is None or history.current is None:
        return None
    probabilities = markov.predict_proba([history.previous], [history.current])
    classifier = bundle.get("next_classifier")
    if classifier is not None and window_features is not None:
        values = dict(window_features)
        for state in bundle["states"]:
            values[f"{CURRENT_PREFIX}{state}"] = float(state == history.current)
        X = one_row(values, classifier["features"])
        clf_probabilities = predict_probabilities(classifier["model"], X, bundle["states"])
        probabilities = combine(probabilities, clf_probabilities, weight)
    # The history only records a CHANGE of action, so "next" can never equal "current".
    result = probabilities[0].copy()
    result[bundle["states"].index(history.current)] = 0.0
    return result / result.sum()


# ----------------------------------------------------------------------
# 4. Putting it together
# ----------------------------------------------------------------------


@dataclass
class LiveState:
    """Everything the overlay needs to draw one frame."""

    raw_label: str | None = None
    raw_confidence: float = 0.0
    probabilities: dict[str, float] = field(default_factory=dict)
    displayed: str | None = None
    displayed_confidence: float = 0.0
    gaze_zone: int = UNKNOWN_ZONE
    next_actions: list[tuple[str, float]] = field(default_factory=list)
    window_frames: int = 0
    window_features: dict[str, float] | None = None
    latest_row: dict[str, float] | None = None
    predicted_now: bool = False


class LivePredictor:
    """Feed it one per-frame feature row at a time; it keeps a ``LiveState`` up to date."""

    def __init__(self, bundle: dict[str, Any], modality: str, config: dict[str, Any]) -> None:
        demo = config["demo"]
        if modality not in bundle["intent"]:
            raise ValueError(f"The demo model has no '{modality}' model; available: {list(bundle['intent'])}")
        self.bundle = bundle
        self.intent_model = bundle["intent"][modality]
        self.window_settings = config["windows"]
        self.window = LiveWindow(config["windows"]["size_seconds"], config["windows"]["min_frames"])
        self.smoother = IntentSmoother(demo["smoothing_votes"], demo["confidence_threshold"])
        self.history = ActionHistory()
        self.zones: deque[int] = deque(maxlen=demo["gaze_zone_frames"])
        self.every_ms = demo["predict_every_seconds"] * 1000.0
        self.hybrid_weight = demo["live_hybrid_weight"]
        self.last_prediction_ms = -np.inf
        self.state = LiveState()

    def predict_window(self, features: dict[str, float]) -> dict[str, float]:
        """Probability of every intent for one window."""
        X = one_row(features, self.intent_model["features"])
        probabilities = predict_probabilities(self.intent_model["model"], X, self.intent_model["labels"])[0]
        return dict(zip(self.intent_model["labels"], probabilities))

    def update(self, timestamp_ms: float, row: dict[str, float]) -> LiveState:
        state = self.state
        state.predicted_now = False
        state.latest_row = row
        self.window.add(timestamp_ms, row)
        state.window_frames = len(self.window.rows)

        if row.get("gaze_valid", 0) > 0.5 and row.get("gaze_zone", UNKNOWN_ZONE) >= 0:
            self.zones.append(int(row["gaze_zone"]))
        state.gaze_zone = Counter(self.zones).most_common(1)[0][0] if self.zones else UNKNOWN_ZONE

        if timestamp_ms - self.last_prediction_ms < self.every_ms or not self.window.ready():
            return state
        self.last_prediction_ms = timestamp_ms
        features = self.window.features(self.window_settings)
        probabilities = self.predict_window(features)
        label = max(probabilities, key=probabilities.get)

        state.predicted_now = True
        state.window_features = features
        state.probabilities = probabilities
        state.raw_label, state.raw_confidence = label, float(probabilities[label])
        state.displayed, state.displayed_confidence = self.smoother.add(label, state.raw_confidence)
        self.history.push(state.displayed)

        next_p = next_action_probabilities(self.bundle, self.history, features, self.hybrid_weight)
        if next_p is not None:
            order = np.argsort(next_p)[::-1][:3]
            state.next_actions = [(self.bundle["states"][i], float(next_p[i])) for i in order]
        return state


# ----------------------------------------------------------------------
# 5. Pointer control
# ----------------------------------------------------------------------


class PointerBackend(Protocol):
    """What pyautogui offers (a fake one is used in the tests)."""

    FAILSAFE: bool

    def size(self) -> tuple[int, int]: ...
    def moveTo(self, x: int, y: int) -> None: ...   # noqa: N802 (pyautogui's name)
    def click(self, button: str = "left") -> None: ...
    def scroll(self, clicks: int) -> None: ...
    def mouseDown(self) -> None: ...                 # noqa: N802
    def mouseUp(self) -> None: ...                   # noqa: N802


class PointerController:
    """Turns stable, confident intents into real mouse actions, with safety rules."""

    def __init__(self, backend: PointerBackend, settings: dict[str, Any]) -> None:
        backend.FAILSAFE = True   # slamming the mouse into a screen corner stops pyautogui
        self.backend = backend
        self.settings = settings
        self.screen_w, self.screen_h = backend.size()
        self.cursor: np.ndarray | None = None
        self.intent: str | None = None
        self.intent_since = 0.0
        self.acted_this_episode = False
        self.last_click = -np.inf
        self.last_scroll = -np.inf
        self.dragging = False

    def screen_point(self, tip_x: float, tip_y: float) -> np.ndarray:
        """Map the fingertip inside the active box onto the whole screen (clamped)."""
        x0, y0, x1, y1 = self.settings["active_box"]
        u = np.clip((tip_x - x0) / (x1 - x0), 0, 1)
        v = np.clip((tip_y - y0) / (y1 - y0), 0, 1)
        return np.array([u * (self.screen_w - 1), v * (self.screen_h - 1)])

    def move(self, tip: tuple[float, float]) -> None:
        target = self.screen_point(*tip)
        smoothing = self.settings["cursor_smoothing"]
        self.cursor = target if self.cursor is None else smoothing * self.cursor + (1 - smoothing) * target
        self.backend.moveTo(int(self.cursor[0]), int(self.cursor[1]))

    def release(self) -> list[str]:
        if self.dragging:
            self.backend.mouseUp()
            self.dragging = False
            return ["drag end"]
        return []

    def update(
        self, now_s: float, intent: str | None, confidence: float,
        tip: tuple[float, float] | None, vertical_velocity: float,
    ) -> list[str]:
        """Call every frame. Returns the actions performed (for display and tests)."""
        s = self.settings
        actions: list[str] = []
        if intent != self.intent:
            if self.intent == "drag":
                actions += self.release()
            self.intent, self.intent_since, self.acted_this_episode = intent, now_s, False

        confident = confidence >= s["confidence_threshold"]
        held = now_s - self.intent_since >= s["min_hold_seconds"]

        if intent in ("move", "drag") and tip is not None and confident:
            self.move(tip)

        if not (confident and held):
            return actions

        if intent in ("left_click", "right_click") and not self.acted_this_episode \
                and now_s - self.last_click >= s["click_cooldown_seconds"]:
            button = "left" if intent == "left_click" else "right"
            self.backend.click(button=button)
            self.last_click, self.acted_this_episode = now_s, True
            actions.append(f"{button} click")
        elif intent == "drag" and not self.dragging:
            self.backend.mouseDown()
            self.dragging = True
            actions.append("drag start")
        elif intent == "scroll" and now_s - self.last_scroll >= s["scroll_interval_seconds"] \
                and vertical_velocity != 0:
            # Hand moving down (positive image velocity) scrolls down (negative in pyautogui).
            clicks = -int(np.sign(vertical_velocity)) * s["scroll_step"]
            self.backend.scroll(clicks)
            self.last_scroll = now_s
            actions.append(f"scroll {clicks:+d}")
        elif intent == "cancel":
            actions += self.release()
        return actions

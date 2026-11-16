"""The action engine: turns gestures into left clicks, right clicks and scrolling.

Design: geometry decides WHEN, the classifier decides WHETHER
------------------------------------------------------------
* **Clicks.** ``PinchDetector`` (frame by frame) reports a quick pinch the
  moment the fingers open again; which finger touched the thumb picks the
  button (index = left, middle = right). The click is only performed if
  the trained classifier recently said "this looks like clicking":
  P(left_click) + P(right_click) >= ``click.gate``. A pinch made while
  moving, resting or scrolling is therefore ignored: this is the project's
  "Midas touch" idea (fusing two signals reduces accidental clicks).
* **Scroll, joystick-style.** When the smoothed intent has been "scroll"
  for a moment, the current fingertip height becomes the NEUTRAL point.
  Fingers above it scroll up, below it scroll down, faster the further
  away, with a small dead zone. Scrolling ends as soon as the two-finger
  shape or the hand disappears for a short grace period.
* **Arm / pause.** The app starts paused. Showing an open palm (the
  "cancel" intent) for ``toggle.hold_seconds`` arms or pauses it; so does
  the 'p' key. Nothing is ever sent to the mouse while paused.

* **Move (optional, off by default).** With "move" in ``enabled_actions``
  the cursor follows the palm like a trackpad in the air (see
  ``pointer.py``). It stays put while pinching or scrolling.

Backends: ``PyAutoGuiBackend`` really clicks/scrolls; ``DryRunBackend``
only records what WOULD have happened (the default, for safe testing).
"""

from __future__ import annotations

import csv
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.app.pinch import FINGERS, PinchDetector, PinchThresholds, Tap
from src.app.pointer import PointerController

BUTTON_FOR_FINGER = {"index": "left", "middle": "right"}
ACTION_FOR_FINGER = {"index": "left_click", "middle": "right_click"}


# ----------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------


class FailSafeTriggered(Exception):
    """The user slammed the mouse into a screen corner (pyautogui failsafe)."""


class DryRunBackend:
    """Records actions instead of performing them."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.cursor = (0.5, 0.5)     # pretend cursor, normalized screen coordinates

    def click(self, button: str) -> None:
        self.calls.append(("click", button))

    def position(self) -> tuple[float, float]:
        return self.cursor

    def move(self, x: float, y: float) -> None:
        self.cursor = (x, y)
        self.calls.append(("move", x, y))

    def scroll(self, amount: int) -> None:
        self.calls.append(("scroll", amount))


class PyAutoGuiBackend:
    """Real mouse actions through pyautogui (macOS: Terminal needs Accessibility permission)."""

    def __init__(self) -> None:
        import pyautogui

        pyautogui.FAILSAFE = True   # mouse in a screen corner -> stop
        pyautogui.PAUSE = 0         # default 0.1 s pause after every call would freeze the app
        self.pyautogui = pyautogui
        self.width, self.height = pyautogui.size()

    def _run(self, function, *args, **kwargs) -> None:
        try:
            function(*args, **kwargs)
        except self.pyautogui.FailSafeException as error:
            raise FailSafeTriggered() from error

    def click(self, button: str) -> None:
        self._run(self.pyautogui.click, button=button)

    def scroll(self, amount: int) -> None:
        self._run(self.pyautogui.scroll, amount)

    def position(self) -> tuple[float, float]:
        x, y = self.pyautogui.position()
        return x / (self.width - 1), y / (self.height - 1)

    def move(self, x: float, y: float) -> None:
        self._run(self.pyautogui.moveTo, round(x * (self.width - 1)), round(y * (self.height - 1)))


# ----------------------------------------------------------------------
# Action log (CSV), used for the functional evaluation
# ----------------------------------------------------------------------


class ActionLog:
    COLUMNS = ["time_s", "event", "detail", "gate", "mode"]

    def __init__(self, path: Path | None) -> None:
        self.rows: list[dict[str, Any]] = []
        self.path = path
        self._file = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("w", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._file, fieldnames=self.COLUMNS)
            self._writer.writeheader()

    def write(self, time_s: float, event: str, detail: str = "", gate: float = np.nan, mode: str = "") -> None:
        row = {"time_s": round(time_s, 3), "event": event, "detail": detail,
               "gate": "" if np.isnan(gate) else round(gate, 3), "mode": mode}
        self.rows.append(row)
        if self._file is not None:
            self._writer.writerow(row)
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


# ----------------------------------------------------------------------
# The engine
# ----------------------------------------------------------------------


@dataclass
class ScrollState:
    active: bool = False
    candidate_since: float | None = None
    neutral_y: float = 0.0
    offset: float = 0.0
    accumulated: float = 0.0
    last_update: float = 0.0
    last_tick: float = -np.inf
    shape_missing_since: float | None = None
    hand_missing_since: float | None = None


@dataclass
class EngineStatus:
    """What the on-screen status bar shows."""

    armed: bool = False
    gate: float = 0.0
    scroll: ScrollState = field(default_factory=ScrollState)
    last_action: str = ""
    last_action_time: float = -np.inf
    message: str = ""
    move: str = "off"   # off / moving / still / hold (only when "move" is enabled)


class ActionEngine:
    """Call ``update`` once per frame with the frame features and the live prediction state."""

    def __init__(self, app_config: dict[str, Any], thresholds: dict[str, PinchThresholds],
                 backend: Any, log: ActionLog | None = None, mode: str = "dry-run",
                 palm_toggle: bool = True) -> None:
        self.cfg = app_config
        self.palm_toggle = palm_toggle   # off for replays (recorded "cancel" trials would toggle)
        self.enabled = set(app_config["enabled_actions"])
        self.backend = backend
        self.log = log or ActionLog(None)
        self.mode = mode
        self.detectors = {finger: PinchDetector(finger, thresholds[finger], app_config["pinch"])
                          for finger in FINGERS}
        self.pending: list[Tap] = []
        self.gate_history: deque[tuple[float, float]] = deque()
        self.last_click = -np.inf
        self.cancel_since: float | None = None
        self.palm_lowered = True      # the palm must be lowered between two toggles
        self.last_toggle = -np.inf
        self.status = EngineStatus()
        self.pointer = PointerController(app_config["move"]) if "move" in self.enabled else None
        self.moves = 0                # cursor moves sent (not logged one by one)
        self.last_hold_reason: str | None = None

    # --- arming --------------------------------------------------------

    def set_armed(self, armed: bool, now_s: float, reason: str) -> None:
        self.status.armed = armed
        self.status.scroll = ScrollState()
        self.pending.clear()
        if self.pointer is not None:
            self.pointer.reset()
            self.status.move = "off"
        self.status.message = ("ARMED" if armed else "PAUSED") + f" ({reason})"
        self.log.write(now_s, "armed" if armed else "paused", reason, mode=self.mode)

    def toggle(self, now_s: float, reason: str) -> None:
        self.last_toggle = now_s
        self.set_armed(not self.status.armed, now_s, reason)

    def check_palm_toggle(self, now_s: float, displayed: str | None) -> None:
        """Open palm ("cancel") held for hold_seconds toggles arm/pause, once per palm.

        Keeping the palm up does not toggle again: it must be lowered first,
        otherwise a long palm would flip between armed and paused.
        """
        settings = self.cfg["toggle"]
        if displayed != "cancel":
            self.cancel_since = None
            self.palm_lowered = True
            return
        if not self.palm_lowered:
            return
        if self.cancel_since is None:
            self.cancel_since = now_s
        held = now_s - self.cancel_since >= settings["hold_seconds"]
        cooled = now_s - self.last_toggle >= settings["cooldown_seconds"]
        if held and cooled:
            self.toggle(now_s, "open palm")
            self.cancel_since, self.palm_lowered = None, False

    # --- performing actions ---------------------------------------------

    def act(self, now_s: float, kind: str, detail: str, call, gate: float = np.nan) -> str:
        try:
            call()
        except FailSafeTriggered:
            self.set_armed(False, now_s, "failsafe: mouse in a screen corner")
            return "failsafe"
        label = f"{kind} {detail}".strip()
        self.status.last_action, self.status.last_action_time = label, now_s
        self.log.write(now_s, kind, detail, gate, self.mode)
        return label

    # --- clicks ----------------------------------------------------------

    def gate_value(self, now_s: float) -> float:
        lookback = self.cfg["click"]["gate_lookback_seconds"]
        while self.gate_history and now_s - self.gate_history[0][0] > lookback:
            self.gate_history.popleft()
        return max((value for _, value in self.gate_history), default=0.0)

    def resolve_taps(self, now_s: float) -> list[Tap]:
        """Taps whose merge window has passed; overlapping index+middle taps keep the tighter pinch."""
        merge = self.cfg["pinch"]["merge_seconds"]
        ready = []
        while self.pending and now_s - self.pending[0].end_s >= merge:
            first = self.pending.pop(0)
            overlapping = [tap for tap in self.pending if tap.start_s < first.end_s and first.start_s < tap.end_s]
            for tap in overlapping:
                self.pending.remove(tap)
            ready.append(min([first, *overlapping], key=lambda tap: tap.min_distance))
        return ready

    def handle_click(self, now_s: float, tap: Tap) -> str | None:
        action = ACTION_FOR_FINGER[tap.finger]
        gate = self.gate_value(now_s)
        if action not in self.enabled:
            return None
        if gate < self.cfg["click"]["gate"]:
            self.log.write(now_s, "click_rejected", f"{action} gate", gate, self.mode)
            return None
        if now_s - self.last_click < self.cfg["click"]["refractory_seconds"]:
            return None
        self.last_click = now_s
        button = BUTTON_FOR_FINGER[tap.finger]
        return self.act(now_s, f"{button}_click", f"{tap.duration:.2f}s",
                        lambda: self.backend.click(button), gate)

    # --- scroll ------------------------------------------------------------

    def update_scroll(self, now_s: float, row: dict[str, float], displayed: str | None,
                      confidence: float) -> list[str]:
        settings = self.cfg["scroll"]
        scroll = self.status.scroll
        hand = row.get("hand_present", 0.0) > 0.5
        # Hysteresis on the finger angles: fingers must be clearly straight to START
        # scrolling, but may bend more while scrolling (moving the hand bends them).
        straight = settings["finger_straight_deg"] if not scroll.active else settings["finger_stay_deg"]
        shape = hand and row.get("hand_angle_index", 0.0) > straight and row.get("hand_angle_middle", 0.0) > straight

        if not scroll.active:
            if "scroll" not in self.enabled:
                return []
            if displayed == "scroll" and confidence >= settings["enter_confidence"] and hand:
                scroll.candidate_since = scroll.candidate_since if scroll.candidate_since is not None else now_s
                # Start only once the two fingers are actually up (the classifier lags ~0.5 s).
                if now_s - scroll.candidate_since >= settings["enter_seconds"] and shape:
                    scroll.active, scroll.neutral_y = True, float(row["hand_index_tip_y"])
                    scroll.accumulated, scroll.last_update = 0.0, now_s
                    self.pending.clear()   # pinches made while entering scroll are not clicks
                    self.log.write(now_s, "scroll_start", f"neutral {scroll.neutral_y:.2f}", mode=self.mode)
            else:
                scroll.candidate_since = None
            return []

        # Leave scroll mode when the hand or the two-finger shape is gone for a while.
        scroll.hand_missing_since = None if hand else (scroll.hand_missing_since or now_s)
        scroll.shape_missing_since = None if shape else (scroll.shape_missing_since or now_s)
        if (scroll.hand_missing_since is not None and now_s - scroll.hand_missing_since >= settings["hand_lost_seconds"]) \
                or (scroll.shape_missing_since is not None and now_s - scroll.shape_missing_since >= settings["shape_grace_seconds"]):
            self.status.scroll = ScrollState()
            self.log.write(now_s, "scroll_end", mode=self.mode)
            return []
        if not hand:
            scroll.last_update = now_s
            return []

        # Joystick: offset from neutral (positive = fingers ABOVE neutral = scroll up).
        scroll.offset = scroll.neutral_y - float(row["hand_index_tip_y"])
        beyond = max(0.0, abs(scroll.offset) - settings["dead_zone"])
        rate = min(settings["gain"] * beyond, settings["max_rate"]) * np.sign(scroll.offset)
        scroll.accumulated += rate * (now_s - scroll.last_update)
        scroll.last_update = now_s
        if now_s - scroll.last_tick < settings["tick_seconds"]:
            return []
        lines = int(scroll.accumulated)          # whole lines only; the remainder carries over
        if lines == 0:
            return []
        scroll.accumulated -= lines
        scroll.last_tick = now_s
        amount = -lines if settings["invert"] else lines
        return [self.act(now_s, "scroll", f"{amount:+d}", lambda: self.backend.scroll(amount))]

    # --- move ----------------------------------------------------------------

    def hold_reason(self, row: dict[str, float]) -> str | None:
        """Why the cursor must stay put on this frame (None = free to move)."""
        if self.status.scroll.active:
            return "scrolling"
        for finger, detector in self.detectors.items():
            if detector.closed:              # stays closed until the fingers reopen (hysteresis)
                return f"pinch {finger}"
        if self.pending:
            return "click pending"
        # Two fingers up, the others curled = about to scroll: do not wander meanwhile.
        straight, curled = self.cfg["scroll"]["finger_straight_deg"], self.cfg["move"]["scroll_pose_curl_deg"]
        if row.get("hand_angle_index", 0.0) > straight and row.get("hand_angle_middle", 0.0) > straight \
                and row.get("hand_angle_ring", 0.0) < curled and row.get("hand_angle_pinky", 0.0) < curled:
            return "scroll pose"
        if self.status.scroll.candidate_since is not None:
            return "scroll starting"
        return None

    def update_pointer(self, now_s: float, position: tuple[float, float] | None,
                       row: dict[str, float]) -> None:
        """Move the cursor with the palm; hold it while pinching, clicking or scrolling."""
        reason = self.hold_reason(row) if position is not None else None
        if reason != self.last_hold_reason:
            if reason is not None:           # logged so a test run shows what stopped the cursor
                self.log.write(now_s, "cursor_hold", reason, mode=self.mode)
            self.last_hold_reason = reason
        target = self.pointer.update(now_s, position, reason is not None, self.backend.position)
        self.status.move = self.pointer.state if reason is None else f"hold ({reason})"
        if target is None:
            return
        try:
            self.backend.move(*target)
            self.moves += 1
        except FailSafeTriggered:
            self.set_armed(False, now_s, "failsafe: mouse in a screen corner")

    # --- one frame -----------------------------------------------------------

    def update(self, now_s: float, row: dict[str, float], live_state: Any,
               pointer: tuple[float, float] | None = None) -> list[str]:
        """Process one frame. ``live_state`` is the LiveState from the demo's LivePredictor;
        ``pointer`` is the palm centre in image coordinates (only used when "move" is enabled)."""
        if live_state.predicted_now and live_state.probabilities:
            p = live_state.probabilities
            self.gate_history.append((now_s, p.get("left_click", 0.0) + p.get("right_click", 0.0)))
        self.status.gate = self.gate_value(now_s)
        if self.palm_toggle:
            self.check_palm_toggle(now_s, live_state.displayed)

        hand = row.get("hand_present", 0.0) > 0.5
        for finger, detector in self.detectors.items():
            tap = detector.update(now_s, hand, float(row.get(f"hand_pinch_{finger}", np.nan)))
            if tap is not None and self.status.armed and not self.status.scroll.active:
                self.pending.append(tap)

        if not self.status.armed:
            return []
        actions = self.update_scroll(now_s, row, live_state.displayed, live_state.displayed_confidence)
        for tap in self.resolve_taps(now_s):
            if self.status.scroll.active:
                continue
            result = self.handle_click(now_s, tap)
            if result:
                actions.append(result)
        if self.pointer is not None and self.status.armed:
            self.update_pointer(now_s, pointer if hand else None, row)
        return actions

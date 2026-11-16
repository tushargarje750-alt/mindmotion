"""Cursor movement from the hand position ("trackpad in the air").

The cursor follows the PALM CENTRE (average of the wrist and the four finger
knuckles). The palm barely moves when a finger pinches, so clicks do not
drag the cursor away, and averaging five landmarks halves the tracking noise.

It is RELATIVE, like a trackpad: hand movement moves the cursor from where it
is now. That means no jumps, ever: not when the hand comes back into view,
not after a click, not after you used the real trackpad in between.

* **Smoothing:** a One Euro filter (steady when the hand is still, quick when
  it moves fast).
* **Acceleration:** slow hand movements use a small gain (precision), fast
  ones a large gain (reach), like a mouse.
* **Hold:** while pinching or scrolling the cursor stays put. When a hold
  starts, the cursor steps back to where it was a moment earlier, because the
  closing fingers have already nudged the hand a little.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Callable

import numpy as np

PALM_LANDMARKS = [0, 5, 9, 13, 17]   # wrist + the four finger knuckles


def palm_centre(hand: np.ndarray | None) -> tuple[float, float] | None:
    """Palm centre in normalized image coordinates (un-mirrored), or None without a hand."""
    if hand is None:
        return None
    x, y = np.asarray(hand)[PALM_LANDMARKS, :2].mean(axis=0)
    return float(x), float(y)


class OneEuroFilter:
    """Casiez et al. 2012: a low-pass filter whose cutoff rises with speed."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self.t_prev: float | None = None
        self.x_prev = 0.0
        self.dx_prev = 0.0

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t: float, x: float) -> float:
        if self.t_prev is None:
            self.t_prev, self.x_prev, self.dx_prev = t, x, 0.0
            return x
        dt = t - self.t_prev
        if dt <= 0:
            return self.x_prev
        a_d = self._alpha(dt, self.d_cutoff)
        dx = a_d * (x - self.x_prev) / dt + (1 - a_d) * self.dx_prev
        a = self._alpha(dt, self.min_cutoff + self.beta * abs(dx))
        x_hat = a * x + (1 - a) * self.x_prev
        self.t_prev, self.x_prev, self.dx_prev = t, x_hat, dx
        return x_hat


class PointerController:
    """Turns palm positions into cursor positions (both normalized 0..1).

    Call ``update`` once per frame. It returns the new cursor position, or
    None when the cursor should not move on this frame.
    """

    def __init__(self, settings: dict[str, Any]) -> None:
        self.cfg = settings
        self.filter_x = OneEuroFilter(settings["min_cutoff"], settings["beta"])
        self.filter_y = OneEuroFilter(settings["min_cutoff"], settings["beta"])
        self.history: deque[tuple[float, float, float]] = deque()   # (time, cursor x, cursor y)
        self.reset()

    def reset(self) -> None:
        self.filter_x.reset()
        self.filter_y.reset()
        self.prev: tuple[float, float, float] | None = None   # filtered hand x, y, time
        self.cursor: tuple[float, float] | None = None
        self.holding = False
        self.hold_until = -np.inf
        self.history.clear()
        self.state = "off"   # for the status bar: off / moving / still / hold

    def gain(self, speed: float) -> float:
        cfg = self.cfg
        blend = np.clip((speed - cfg["speed_slow"]) / (cfg["speed_fast"] - cfg["speed_slow"]), 0.0, 1.0)
        return cfg["gain_slow"] + (cfg["gain_fast"] - cfg["gain_slow"]) * float(blend)

    def _snapback(self, now_s: float) -> tuple[float, float] | None:
        """Where the cursor was ``snapback_seconds`` ago, if it has moved since."""
        cutoff = now_s - self.cfg["snapback_seconds"]
        if not self.history or self.history[-1][0] <= cutoff:
            return None                                    # no recent movement to undo
        older = [entry for entry in self.history if entry[0] <= cutoff]
        _, x, y = older[-1] if older else self.history[0]
        self.history.clear()
        self.cursor = (x, y)
        return self.cursor

    def update(self, now_s: float, position: tuple[float, float] | None, hold: bool,
               current: Callable[[], tuple[float, float]]) -> tuple[float, float] | None:
        """``position``: palm centre (un-mirrored image coords) or None; ``hold``: keep the
        cursor still (pinching / scrolling); ``current``: reads the real cursor position."""
        if position is None:
            self.filter_x.reset()
            self.filter_y.reset()
            self.prev, self.state = None, "off"
            return None
        x = self.filter_x(now_s, position[0])
        y = self.filter_y(now_s, position[1])

        if hold:
            target = None if self.holding else self._snapback(now_s)
            self.holding, self.hold_until = True, now_s + self.cfg["release_seconds"]
            self.prev, self.state = None, "hold"
            return target
        if now_s < self.hold_until:
            self.prev, self.state = None, "hold"
            return None
        self.holding = False

        if self.prev is None or now_s - self.prev[2] > self.cfg["max_gap_seconds"]:
            # (Re)start from wherever the cursor is now: never a jump.
            self.prev, self.cursor, self.state = (x, y, now_s), current(), "still"
            return None
        px, py, pt = self.prev
        dt = now_s - pt
        if dt <= 0:
            return None
        dx, dy = -(x - px), y - py          # the camera image is not mirrored: flip x
        if self.cfg.get("invert_x"):
            dx = -dx
        if self.cfg.get("invert_y"):
            dy = -dy
        self.prev = (x, y, now_s)
        speed = math.hypot(dx, dy) / dt
        if speed < self.cfg["still_speed"]:
            self.state = "still"
            return None
        gain = self.gain(speed)
        margin = self.cfg["edge_margin"]    # stay out of the corners (pyautogui failsafe)
        self.cursor = (float(np.clip(self.cursor[0] + gain * dx, margin, 1 - margin)),
                       float(np.clip(self.cursor[1] + gain * dy, margin, 1 - margin)))
        self.history.append((now_s, *self.cursor))
        while self.history and now_s - self.history[0][0] > 1.0:
            self.history.popleft()
        self.state = "moving"
        return self.cursor

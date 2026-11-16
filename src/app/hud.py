"""Status bar drawn above the demo view: armed state, click gate, pinch meters, scroll."""

from __future__ import annotations

import cv2
import numpy as np

from src.app.engine import ActionEngine

FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (24, 22, 22)
WHITE = (240, 240, 240)
GREY = (150, 150, 150)
DARK = (70, 70, 70)
GREEN = (90, 200, 90)
ORANGE = (60, 150, 240)
RED = (70, 70, 230)
BLUE = (210, 150, 60)
BAR_HEIGHT = 96
PINCH_RANGE = 0.8   # pinch meters show distances 0 .. 0.8


def text(img: np.ndarray, message: str, x: int, y: int, scale: float = 0.5,
         color: tuple[int, int, int] = WHITE, thickness: int = 1) -> None:
    cv2.putText(img, message, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def meter(img: np.ndarray, x: int, y: int, width: int, value: float, maximum: float,
          color: tuple[int, int, int], marks: list[float] = ()) -> None:
    """Horizontal bar with optional threshold marks (thin white lines)."""
    cv2.rectangle(img, (x, y), (x + width, y + 10), DARK, -1)
    if not np.isnan(value):
        filled = int(np.clip(value / maximum, 0, 1) * width)
        cv2.rectangle(img, (x, y), (x + filled, y + 10), color, -1)
    for mark in marks:
        mx = x + int(np.clip(mark / maximum, 0, 1) * width)
        cv2.line(img, (mx, y - 3), (mx, y + 13), WHITE, 1)


def status_bar(engine: ActionEngine, width: int, now_s: float) -> np.ndarray:
    status = engine.status
    bar = np.empty((BAR_HEIGHT, width, 3), dtype=np.uint8)
    bar[:] = BG

    if not status.armed:
        badge, color = "PAUSED", GREY
    elif engine.mode == "live":
        badge, color = "ARMED - LIVE", RED
    else:
        badge, color = "ARMED - DRY RUN", ORANGE
    cv2.rectangle(bar, (10, 10), (230, 46), color, 2)
    text(bar, badge, 20, 36, 0.65, color, 2)
    text(bar, "arm/pause: palm 1 s or Enter in Terminal", 10, 72, 0.42, GREY)

    x = 260
    text(bar, f"click gate {status.gate:.2f}", x, 24, 0.45, WHITE)
    gate = engine.cfg["click"]["gate"]
    meter(bar, x, 34, 160, status.gate, 1.0, GREEN if status.gate >= gate else BLUE, [gate])

    for row, finger in enumerate(("index", "middle")):
        detector = engine.detectors[finger]
        y = 60 + row * 22
        label = "L index " if finger == "index" else "R middle"
        text(bar, label, x, y + 9, 0.42, GREY)
        meter(bar, x + 75, y, 85, detector.distance, PINCH_RANGE,
              GREEN if detector.closed else BLUE,
              [detector.thresholds.close, detector.thresholds.open])

    x = 460
    scroll = status.scroll
    if scroll.active:
        text(bar, "SCROLL", x, 24, 0.55, GREEN, 2)
        dead = engine.cfg["scroll"]["dead_zone"]
        # offset bar: centre = neutral, right = fingers up
        centre, half = x + 90, 80
        cv2.rectangle(bar, (centre - half, 34), (centre + half, 44), DARK, -1)
        end = centre + int(np.clip(scroll.offset / 0.2, -1, 1) * half)
        cv2.rectangle(bar, (min(centre, end), 34), (max(centre, end), 44), GREEN, -1)
        dz = int(dead / 0.2 * half)
        cv2.rectangle(bar, (centre - dz, 32), (centre + dz, 46), WHITE, 1)
        text(bar, "down", x, 60, 0.4, GREY)
        text(bar, "up", centre + half - 14, 60, 0.4, GREY)
    else:
        text(bar, "scroll: off", x, 24, 0.45, GREY)

    if engine.pointer is not None:
        colour = GREEN if status.move == "moving" else ORANGE if status.move.startswith("hold") else GREY
        text(bar, f"cursor: {status.move}", x, 88, 0.45, colour)

    if now_s - status.last_action_time < 1.5 and status.last_action:
        text(bar, status.last_action.replace("_", " ").upper(), max(x + 200, width - 330), 40, 0.8, ORANGE, 2)
    if status.message:
        text(bar, status.message, max(x + 200, width - 330), 72, 0.45, GREY)
    return bar

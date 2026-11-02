"""Draw the live demo window: camera view on the left, information panel on the right.

Pure drawing (NumPy image in, NumPy image out), so it can be tested and
rendered without a camera or a screen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.capture.drawing import draw_face, draw_hand
from src.capture.landmarker import FrameLandmarks
from src.demo.live import UNKNOWN_ZONE, LiveState

FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_BG = (32, 28, 28)
WHITE = (240, 240, 240)
GREY = (150, 150, 150)
DARK = (70, 70, 70)
BLUE = (210, 150, 60)
GREEN = (90, 200, 90)
ORANGE = (60, 150, 240)
RED = (70, 70, 230)
PURPLE = (190, 120, 150)

INTENT_COLORS = {
    "idle": GREY, "move": BLUE, "left_click": GREEN, "right_click": (60, 200, 200),
    "scroll": PURPLE, "drag": ORANGE, "cancel": RED, "confused": (200, 200, 90),
}


@dataclass
class OverlayInfo:
    """Things the panel shows that are not part of the prediction state."""

    fps: float = 0.0
    modality: str = "all"
    model_name: str = ""
    control: bool = False
    synthetic_model: bool = False
    truth: str | None = None                 # replay only: what the person was really doing
    actions: list[str] = field(default_factory=list)


def pretty(label: str | None) -> str:
    return "-" if label is None else label.replace("_", " ")


def text(canvas: np.ndarray, message: str, x: int, y: int, scale: float = 0.55,
         color: tuple[int, int, int] = WHITE, thickness: int = 1) -> None:
    cv2.putText(canvas, message, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def bar(canvas: np.ndarray, x: int, y: int, width: int, height: int, fraction: float,
        color: tuple[int, int, int]) -> None:
    cv2.rectangle(canvas, (x, y), (x + width, y + height), DARK, -1)
    filled = int(np.clip(fraction, 0, 1) * width)
    if filled > 0:
        cv2.rectangle(canvas, (x, y), (x + filled, y + height), color, -1)


def camera_view(image: np.ndarray | None, landmarks: FrameLandmarks | None, height: int) -> np.ndarray:
    """Mirrored camera image (or black, for replays) with landmarks, scaled to ``height``."""
    if image is None or image.size == 0 or image.shape[0] < 10:
        width = int(height * 16 / 9)
        view = np.zeros((height, width, 3), dtype=np.uint8)
    else:
        view = cv2.flip(image, 1)
        view = cv2.resize(view, (int(view.shape[1] * height / view.shape[0]), height))
    if landmarks is not None:
        if landmarks.face_present:
            draw_face(view, landmarks.face, 1, mirror=True)
        if landmarks.hand_present:
            draw_hand(view, landmarks.hand, 4, 2, mirror=True)
    return view


def gaze_grid(canvas: np.ndarray, x: int, y: int, width: int, height: int, zone: int) -> None:
    """3x3 grid with the current gaze zone filled in."""
    cell_w, cell_h = width // 3, height // 3
    for index in range(9):
        row, column = divmod(index, 3)
        top_left = (x + column * cell_w, y + row * cell_h)
        bottom_right = (top_left[0] + cell_w - 3, top_left[1] + cell_h - 3)
        color = GREEN if index == zone else DARK
        cv2.rectangle(canvas, top_left, bottom_right, color, -1)
    if zone == UNKNOWN_ZONE:
        text(canvas, "no gaze zone", x + 8, y + height // 2 + 5, 0.45, GREY)


def info_panel(state: LiveState, info: OverlayInfo, width: int, height: int) -> np.ndarray:
    panel = np.empty((height, width, 3), dtype=np.uint8)
    panel[:] = PANEL_BG
    x, inner = 18, width - 36
    y = 30

    text(panel, "INTENT", x, y, 0.5, GREY)
    if info.truth is not None:
        text(panel, f"truth: {pretty(info.truth)}", x + 150, y, 0.5, GREY)
    y += 38
    color = INTENT_COLORS.get(state.displayed or "", GREY)
    label = pretty(state.displayed) if state.displayed else ("waiting..." if not state.probabilities else "unsure")
    text(panel, label.upper(), x, y, 1.0, color, 2)
    y += 14
    bar(panel, x, y, inner, 12, state.displayed_confidence, color)
    y += 30
    text(panel, f"confidence {state.displayed_confidence:.2f}   raw: {pretty(state.raw_label)} "
                f"{state.raw_confidence:.2f}", x, y, 0.42, GREY)
    y += 26

    top = sorted(state.probabilities.items(), key=lambda item: item[1], reverse=True)[:3]
    for name, probability in top:
        text(panel, pretty(name), x, y + 11, 0.45, WHITE)
        bar(panel, x + 120, y, inner - 170, 12, probability, INTENT_COLORS.get(name, GREY))
        text(panel, f"{probability:.2f}", x + inner - 40, y + 11, 0.42, GREY)
        y += 22
    y += max(0, 3 - len(top)) * 22 + 14

    text(panel, "GAZE ZONE", x, y, 0.5, GREY)
    y += 10
    gaze_grid(panel, x, y, 150, 90, state.gaze_zone)
    text(panel, "NEXT ACTION", x + 175, y + 6, 0.5, GREY)
    if state.next_actions:
        for row, (name, probability) in enumerate(state.next_actions):
            line_y = y + 30 + row * 24
            text(panel, pretty(name), x + 175, line_y + 10, 0.45, WHITE)
            bar(panel, x + 280, line_y, inner - 330, 11, probability, PURPLE)
            text(panel, f"{probability:.2f}", x + inner - 40, line_y + 10, 0.42, GREY)
    else:
        text(panel, "(no sequence model)" if not state.probabilities else "(waiting)",
             x + 175, y + 40, 0.42, GREY)
    y += 120

    for action in info.actions[-2:]:
        text(panel, f"> {action}", x, y, 0.45, ORANGE)
        y += 20

    footer = height - 46
    text(panel, f"FPS {info.fps:4.1f}   modality: {info.modality}   model: {info.model_name}",
         x, footer, 0.42, GREY)
    control = "CONTROL ON - mouse is live" if info.control else "control off (display only)"
    text(panel, control, x, footer + 20, 0.42, RED if info.control else GREY)
    text(panel, "keys: 1 all  2 hand  3 face  4 gaze   q quit", x, footer + 38, 0.38, DARK)
    if info.synthetic_model:
        text(panel, "SYNTHETIC MODEL - not for real webcams", x, footer - 22, 0.45, RED)
    return panel


def render(image: np.ndarray | None, landmarks: FrameLandmarks | None, state: LiveState,
           info: OverlayInfo, display_height: int, panel_width: int) -> np.ndarray:
    """The complete demo window."""
    view = camera_view(image, landmarks, display_height)
    panel = info_panel(state, info, panel_width, display_height)
    return np.hstack([view, panel])

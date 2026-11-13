"""Measure one person's pinch distances and save their pinch thresholds (about 15 seconds).

It starts by itself once your open hand has been visible for a second
(3-2-1 countdown). Then four phases of ~3 seconds each, shown on screen:
1. open hand, palm to the camera      -> "not pinching"
2. point with the index finger         -> "not pinching" (thumb often comes close here!)
3. pinch thumb + INDEX and hold        -> "pinching" for the index finger
4. pinch thumb + MIDDLE and hold       -> "pinching" for the middle finger

The thresholds go between the two (see ``pinch.thresholds_from_samples``)
and are saved to ``data/app/pinch/<participant>.json``.

Run::

    python -m src.app.calibrate_pinch --participant P01
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Any

import cv2
import numpy as np

from src.app.pinch import FINGERS, PinchThresholds, calibration_path, save_thresholds, thresholds_from_samples
from src.app.settings import load_app_config
from src.capture.drawing import draw_hand, draw_text_lines
from src.features.frame_features import extract_frame_features

PHASES = [
    ("open", "OPEN HAND - palm to the camera, fingers spread"),
    ("point", "POINT - index finger up, other fingers relaxed"),
    ("pinch_index", "PINCH thumb + INDEX and HOLD"),
    ("pinch_middle", "PINCH thumb + MIDDLE and HOLD"),
]
WINDOW = "MindMotion - pinch calibration"


def thresholds_for_phases(
    samples: dict[str, dict[str, list[float]]], settings: dict[str, Any]
) -> tuple[dict[str, PinchThresholds], list[str]]:
    """Thresholds per finger from the four phases, plus warnings about cross-pinching.

    ``samples[phase][finger]`` = distances measured for that finger in that phase.
    """
    thresholds, warnings = {}, []
    for finger in FINGERS:
        relaxed = samples["open"][finger] + samples["point"][finger]
        pinched = samples[f"pinch_{finger}"][finger]
        thresholds[finger] = thresholds_from_samples(np.array(relaxed), np.array(pinched), settings)

    # When pinching one finger, does the OTHER finger also look pinched?
    for finger, other in (("index", "middle"), ("middle", "index")):
        during = np.array(samples[f"pinch_{other}"][finger])
        if len(during) and np.median(during) < thresholds[finger].close:
            warnings.append(f"When you pinch the {other} finger, your {finger} finger also touches the thumb. "
                            "The tighter pinch wins, but keep the other finger away for reliable clicks.")
    return thresholds, warnings


def show_frame(view: np.ndarray, show: bool) -> int:
    """Display a frame and return the key pressed (-1 if none or not showing)."""
    if not show:
        return -1
    cv2.imshow(WINDOW, view)
    key = cv2.waitKey(1)
    return -1 if key == -1 else key & 0xFF


def camera_view(image: np.ndarray | None, landmarks: Any) -> np.ndarray:
    view = np.zeros((720, 1280, 3), dtype=np.uint8) if image is None else cv2.flip(image, 1)
    if landmarks.hand_present:
        draw_hand(view, landmarks.hand, 4, 2, mirror=True)
    return view


def run(config: dict[str, Any], app_config: dict[str, Any], stream: Any,
        show: bool = True) -> dict[str, dict[str, list[float]]] | None:
    """Show the four phases and collect pinch distances. Returns None if the user quit.

    It starts BY ITSELF once a hand has been visible for a moment (plus a short
    countdown), because on macOS the OpenCV window often does not receive key
    presses. SPACE still starts it immediately if the window has focus.
    """
    settings = app_config["pinch_calibration"]
    samples = {phase: {finger: [] for finger in FINGERS} for phase, _ in PHASES}

    hand_since: float | None = None
    countdown_from: float | None = None
    while True:
        item = stream.next()
        if item is None:
            return None
        image, landmarks, _ = item
        now = landmarks.timestamp_ms / 1000.0
        if landmarks.hand_present:
            hand_since = now if hand_since is None else hand_since
        else:
            hand_since, countdown_from = None, None          # hand gone: start over
        if countdown_from is None and hand_since is not None \
                and now - hand_since >= settings["auto_start_hand_seconds"]:
            countdown_from = now
        remaining = None if countdown_from is None else settings["countdown_seconds"] - (now - countdown_from)

        view = camera_view(image, landmarks)
        status = (f"Starting in {math.ceil(remaining)}...  keep your OPEN hand up" if remaining is not None
                  else "Show your OPEN hand to the camera to start")
        draw_text_lines(view, ["Pinch calibration (about 15 s)", status,
                               "Hand in the middle of the view, palm toward the camera."])
        key = show_frame(view, show)
        if key in (ord("q"), 27):
            return None
        if key == 32 or (remaining is not None and remaining <= 0):
            break

    for phase, instruction in PHASES:
        start = None
        while True:
            item = stream.next()
            if item is None:
                return None
            image, landmarks, _ = item
            now = landmarks.timestamp_ms / 1000.0
            start = now if start is None else start
            elapsed = now - start
            if elapsed >= settings["phase_seconds"]:
                break
            row = extract_frame_features(landmarks, config)
            if elapsed >= settings["skip_seconds"] and row["hand_present"] > 0.5:
                for finger in FINGERS:
                    samples[phase][finger].append(float(row[f"hand_pinch_{finger}"]))
            view = camera_view(image, landmarks)
            draw_text_lines(view, [instruction, f"{settings['phase_seconds'] - elapsed:.1f} s",
                                   f"index {row['hand_pinch_index']:.2f}   middle {row['hand_pinch_middle']:.2f}"])
            if show_frame(view, show) in (ord("q"), 27):
                return None
    return samples


def main() -> int:
    from src.config import load_config, project_path
    from src.demo.live_demo import CameraStream

    parser = argparse.ArgumentParser(description="Measure a person's pinch distances for the gesture app.")
    parser.add_argument("--participant", required=True, help="Participant id, e.g. P01.")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--app-config", default=None, help="Path to app.yaml.")
    parser.add_argument("--camera", type=int, default=None, help="Camera index.")
    args = parser.parse_args()

    config, app_config = load_config(args.config), load_app_config(args.app_config)
    try:
        stream = CameraStream(config, args.camera)
    except (RuntimeError, FileNotFoundError) as error:
        print(f"Error: {error}")
        return 1
    try:
        samples = run(config, app_config, stream)
    finally:
        stream.close()
        cv2.destroyAllWindows()
    if samples is None:
        print("Calibration cancelled; nothing saved.")
        return 1

    try:
        thresholds, warnings = thresholds_for_phases(samples, app_config["pinch_calibration"])
    except ValueError as error:
        print(f"Calibration failed: {error}")
        return 1
    path = save_thresholds(thresholds, calibration_path(project_path(app_config["paths"]["pinch_calibration"]),
                                                        args.participant))
    for finger, t in thresholds.items():
        relaxed = np.percentile(samples["open"][finger] + samples["point"][finger], 5)
        pinched = np.median(samples[f"pinch_{finger}"][finger])
        print(f"{finger:6s}: pinched {pinched:.2f}, relaxed {relaxed:.2f}  ->  close < {t.close:.2f}, open > {t.open:.2f}")
    for warning in warnings:
        print(f"Warning: {warning}")
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Live demo: webcam -> landmarks -> features -> rolling window -> model -> screen.

Shows, in real time:
* the camera view with hand and face landmarks,
* the recognized intent with a confidence bar (smoothed, see ``live.py``),
* the three most likely intents,
* a 3x3 grid with the estimated gaze zone (needs the participant's calibration),
* the top-3 predicted NEXT actions,
* the frame rate.

Keys: ``1`` all features, ``2`` hand only, ``3`` face only, ``4`` gaze only
(see live how each modality alone performs), ``q`` or ``Esc`` to quit.

Replay mode (``--replay``) plays a recorded session through exactly the
same pipeline instead of the webcam, showing the true intent next to the
prediction. Useful for testing, for presentations, and for seeing how
the model does on one specific recording.

Pointer control (``--control``) is OFF by default. When on, confident and
stable intents move the real mouse, click, scroll and drag, with strict
safety rules (see ``live.py``). ``pyautogui.FAILSAFE`` is enabled: move
the mouse quickly into a screen corner to stop it.

Run::

    python -m src.demo.train_demo                         # first: train the demo model
    python -m src.demo.live_demo --participant P01        # webcam, gaze zones from P01's calibration
    python -m src.demo.live_demo --participant P01 --modality hand
    python -m src.demo.live_demo --replay data/raw/P01_S1_<date>.parquet
    python -m src.demo.live_demo --participant P01 --control   # really move the mouse
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd

from src.calibration.gaze_mapping import load_calibration
from src.capture.landmarker import FrameLandmarks
from src.capture.webcam_test import update_fps
from src.dataset.raw_format import load_session, raw_row_to_frame
from src.demo.live import LivePredictor, LiveState, PointerController
from src.demo.overlay import OverlayInfo, render
from src.features.frame_features import extract_frame_features

MODALITY_KEYS = {ord("1"): "all", ord("2"): "hand", ord("3"): "face", ord("4"): "gaze"}
QUIT_KEYS = {ord("q"), ord("Q"), 27}
WINDOW_NAME = "Intent Pointer - Live Demo"


# ----------------------------------------------------------------------
# Where frames come from
# ----------------------------------------------------------------------


class CameraStream:
    """Webcam frames + MediaPipe landmarks."""

    def __init__(self, config: dict[str, Any], camera_index: int | None) -> None:
        from src.capture.landmarker import MultimodalLandmarker
        from src.collection.screen import CameraSource
        from src.config import mediapipe_model_path

        camera = config["camera"]
        index = camera["index"] if camera_index is None else camera_index
        self.source = CameraSource(index, camera["width"], camera["height"])
        self.landmarker = MultimodalLandmarker(
            mediapipe_model_path(config, "hand"), mediapipe_model_path(config, "face"), config["landmarker"])

    def next(self) -> tuple[np.ndarray, FrameLandmarks, str | None] | None:
        image, timestamp_ms = self.source.read()
        if image is None:
            return None
        return image, self.landmarker.process(image, timestamp_ms), None

    def close(self) -> None:
        self.source.close()
        self.landmarker.close()


class ReplayStream:
    """Frames of a recorded raw session, optionally at their original speed."""

    def __init__(self, path: Path, pace: bool) -> None:
        self.rows = load_session(path).to_dict("records")
        self.position = 0
        self.pace = pace
        self.started: float | None = None
        first = self.rows[0] if self.rows else {}
        self.participant = str(first.get("meta_participant", ""))
        self.synthetic = bool(first.get("meta_synthetic", False))

    def next(self) -> tuple[None, FrameLandmarks, str | None] | None:
        if self.position >= len(self.rows):
            return None
        row = self.rows[self.position]
        self.position += 1
        frame = raw_row_to_frame(row)
        if self.pace:   # wait until this frame's original time has come
            now = time.perf_counter()
            self.started = now - frame.timestamp_ms / 1000 if self.started is None else self.started
            delay = self.started + frame.timestamp_ms / 1000 - now
            if delay > 0:
                time.sleep(delay)
        truth = row["meta_intent"] if row["meta_phase"] == "active" else f"({row['meta_phase']})"
        return None, frame, truth

    def close(self) -> None:
        pass


# ----------------------------------------------------------------------
# The app: one step per frame
# ----------------------------------------------------------------------


class DemoApp:
    """Turns one frame into one rendered demo image (testable without a screen)."""

    def __init__(self, bundle: dict[str, Any], config: dict[str, Any], modality: str,
                 calibration: Any = None, controller: PointerController | None = None) -> None:
        self.bundle, self.config, self.calibration = bundle, config, calibration
        self.controller = controller
        self.predictors: dict[str, LivePredictor] = {}
        self.info = OverlayInfo(model_name=bundle["model_name"], control=controller is not None,
                                synthetic_model=bundle["synthetic"])
        self.set_modality(modality)
        self.last_time: float | None = None

    def set_modality(self, modality: str) -> None:
        if modality not in self.predictors:
            self.predictors[modality] = LivePredictor(self.bundle, modality, self.config)
        self.modality = modality
        self.info.modality = modality

    def step(self, image: np.ndarray | None, landmarks: FrameLandmarks,
             truth: str | None = None) -> tuple[np.ndarray, LiveState]:
        row = extract_frame_features(landmarks, self.config, self.calibration)
        state = self.predictors[self.modality].update(landmarks.timestamp_ms, row)
        now_s = landmarks.timestamp_ms / 1000.0

        if self.controller is not None:
            tip = (row["hand_index_tip_x"], row["hand_index_tip_y"]) if row["hand_present"] > 0.5 else None
            velocity = (state.window_features or {}).get("hand_vertical_velocity_mean", 0.0)
            actions = self.controller.update(now_s, state.displayed, state.displayed_confidence, tip, velocity)
            self.info.actions = (self.info.actions + actions)[-5:]

        if self.last_time is not None:
            self.info.fps = update_fps(self.info.fps, now_s - self.last_time, self.config["display"]["fps_smoothing"])
        self.last_time = now_s
        self.info.truth = truth
        demo = self.config["demo"]
        canvas = render(image, landmarks, state, self.info, demo["display_height"], demo["panel_width"])
        return canvas, state


def run_loop(app: DemoApp, stream: Any, show: bool, max_frames: int | None = None,
             recorder: Any = None) -> list[tuple[str | None, str | None]]:
    """Run until the stream ends, q is pressed or ``max_frames`` is reached.

    Returns (truth, displayed intent) per frame, used to score replays.
    """
    history = []
    frames = 0
    while max_frames is None or frames < max_frames:
        item = stream.next()
        if item is None:
            break
        image, landmarks, truth = item
        canvas, state = app.step(image, landmarks, truth)
        history.append((truth, state.displayed))
        frames += 1
        if recorder is not None:
            recorder.write(canvas)
        if show:
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in QUIT_KEYS:
                break
            if key in MODALITY_KEYS:
                app.set_modality(MODALITY_KEYS[key])
    return history


def replay_agreement(history: list[tuple[str | None, str | None]]) -> float | None:
    """Fraction of active-phase frames where the displayed intent matched the truth.

    The first second of every trial is excluded: the window still contains
    the previous phase, and the smoother needs a few votes to switch.
    """
    matches, current, run_length = [], None, 0
    for truth, shown in history:
        run_length = run_length + 1 if truth == current else 1
        current = truth
        if truth is None or truth.startswith("(") or run_length <= 30:
            continue
        matches.append(shown == truth)
    return float(np.mean(matches)) if matches else None


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------


def make_controller(config: dict[str, Any]) -> PointerController:
    try:
        import pyautogui
    except ImportError as error:
        raise RuntimeError("--control needs pyautogui:  pip install pyautogui") from error
    pyautogui.PAUSE = 0          # pyautogui waits 0.1 s after every call by default; that would freeze the demo
    print("=" * 70)
    print("WARNING: pointer control is ON. Confident intents will move, click, scroll and drag")
    print("your REAL mouse. To stop: press q in the demo window, or move the mouse quickly into")
    print("a screen corner (pyautogui failsafe). macOS: allow Terminal under System Settings ->")
    print("Privacy & Security -> Accessibility, or nothing will happen.")
    print("=" * 70)
    time.sleep(3)
    return PointerController(pyautogui, config["demo"]["control"])


def main() -> int:
    from src.config import load_config, project_path

    parser = argparse.ArgumentParser(description="Real-time intent recognition demo.")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--model", default=None, help="Demo model bundle (default: demo.model_path).")
    parser.add_argument("--participant", default=None, help="Use this participant's gaze calibration.")
    parser.add_argument("--modality", choices=["all", "hand", "face", "gaze"], default="all",
                        help="Features to use (switch live with keys 1-4).")
    parser.add_argument("--camera", type=int, default=None, help="Camera index (default: from config).")
    parser.add_argument("--replay", default=None, help="Play a recorded raw session instead of the webcam.")
    parser.add_argument("--fast", action="store_true", help="Replay as fast as possible (no real-time pacing).")
    parser.add_argument("--record", default=None, help="Also save the demo window as a video (.mp4).")
    parser.add_argument("--control", action="store_true", help="Really move/click the mouse (OFF by default).")
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = Path(args.model) if args.model else project_path(config["demo"]["model_path"])
    if not model_path.exists():
        print(f"Demo model not found: {model_path}")
        print("Train it first:  python -m src.demo.train_demo")
        return 1
    if args.control and args.replay:
        print("--control cannot be combined with --replay (it would click based on a recording).")
        return 1
    bundle = joblib.load(model_path)
    print(f"Demo model: {bundle['model_name']}, trained {bundle['created']} on "
          f"{', '.join(bundle['participants'])} ({bundle['n_windows']} windows)")
    if bundle["synthetic"] and not args.replay:
        print("WARNING: this demo model was trained on SYNTHETIC data and will not work on a real webcam.")
        print("Record real data and run  python -m src.demo.train_demo  first.")

    try:
        stream = ReplayStream(Path(args.replay), pace=not args.fast) if args.replay \
            else CameraStream(config, args.camera)
    except (RuntimeError, FileNotFoundError) as error:
        print(f"Error: {error}")
        return 1

    participant = args.participant or (stream.participant if args.replay else None)
    calibration_dir = project_path(config["paths"]["calibration"])
    if args.replay and stream.synthetic:
        calibration_dir = project_path(config["synthetic"]["output_root"]) / "calibration"
    calibration = load_calibration(calibration_dir, participant) if participant else None
    if calibration is None:
        print("No gaze calibration loaded: gaze zone shown as unknown. Use --participant <id> "
              "(run src.calibration.gaze_calibration first).")

    recorder = None
    try:
        controller = make_controller(config) if args.control else None
        app = DemoApp(bundle, config, args.modality, calibration, controller)
        if args.record:
            demo = config["demo"]
            width = int(demo["display_height"] * 16 / 9) + demo["panel_width"]
            recorder = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                       config["collection"]["fps"], (width, demo["display_height"]))
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        history = run_loop(app, stream, show=True, recorder=recorder)
    except (RuntimeError, ValueError) as error:
        print(f"Error: {error}")
        return 1
    finally:
        if recorder is not None:
            recorder.release()
        stream.close()
        cv2.destroyAllWindows()

    if args.replay:
        agreement = replay_agreement(history)
        if agreement is not None:
            print(f"Replay: displayed intent matched the true intent on {agreement:.0%} of active frames"
                  " (first second of each trial excluded).")
    if args.record:
        print(f"Saved video: {args.record}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

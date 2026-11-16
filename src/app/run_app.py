"""MindMotion gesture app: left click, right click and scroll from the webcam.

Point with your trackpad as usual (or add ``--move`` to move the cursor with
your hand, experimental). Gestures do the rest:

* **Left click:**  quick pinch of thumb + INDEX finger, then release
* **Right click:** quick pinch of thumb + MIDDLE finger, then release
* **Scroll:**      index + middle finger up; hold still for a moment, then move
                   the fingers UP to scroll up or DOWN to scroll down (like a
                   joystick: further away = faster, back to the start = stop)
* **Arm / pause:** open palm toward the camera for 1 second, or press Enter in Terminal

The app starts PAUSED and in DRY-RUN mode: it shows and logs what it would
do but never touches the mouse. Add ``--live`` to really click and scroll.

Pipeline per frame (everything from the course project is reused):
webcam -> MediaPipe landmarks -> frame features -> LivePredictor (rolling
1 s window -> demo model -> smoothed intent) -> ActionEngine -> mouse.

Run::

    python -m src.app.calibrate_pinch --participant P01   # once per person
    python -m src.app.run_app --participant P01            # dry run (safe)
    python -m src.app.run_app --participant P01 --live     # really control the mouse
    python -m src.app.run_app --replay data/raw/P01_S1_<date>.parquet   # test on a recording
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np

from src.app.engine import ActionEngine, ActionLog, DryRunBackend, PyAutoGuiBackend
from src.app.hud import status_bar
from src.app.pointer import palm_centre
from src.app.pinch import PinchThresholds, calibration_path, default_thresholds, load_thresholds, widen
from src.app.settings import load_app_config
from src.calibration.gaze_mapping import load_calibration
from src.capture.landmarker import FrameLandmarks
from src.demo.live import LivePredictor
from src.demo.overlay import OverlayInfo, render
from src.features.frame_features import extract_frame_features

WINDOW = "MindMotion App"


class TerminalCommands:
    """Read commands typed in Terminal while the app runs (Terminal always has keyboard focus).

    Enter alone = arm/pause, "q" + Enter = quit. On macOS the OpenCV window
    often does not receive key presses, so this is the reliable way.
    """

    def __init__(self) -> None:
        import threading

        self.lines: list[str] = []
        self.lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in sys.stdin:
            with self.lock:
                self.lines.append(line.strip().lower())

    def poll(self) -> list[str]:
        with self.lock:
            lines, self.lines = self.lines, []
        return lines


QUIT_KEYS = {ord("q"), ord("Q"), 27}
TOGGLE_KEYS = {ord("p"), ord("P"), 13, 10, 32}   # p, Enter, SPACE in the app window


class AppRunner:
    """One frame in, one rendered window image (plus performed actions) out."""

    def __init__(self, bundle: dict[str, Any], config: dict[str, Any], app_config: dict[str, Any],
                 engine: ActionEngine, gaze_calibration: Any = None) -> None:
        self.config, self.app_config = config, app_config
        self.predictor = LivePredictor(bundle, "all", config)
        self.engine = engine
        self.gaze_calibration = gaze_calibration
        self.info = OverlayInfo(model_name=bundle["model_name"], synthetic_model=bundle["synthetic"],
                                control=engine.mode == "live")

    def step(self, image: np.ndarray | None, landmarks: FrameLandmarks,
             truth: str | None = None, draw: bool = True) -> tuple[np.ndarray | None, list[str]]:
        row = extract_frame_features(landmarks, self.config, self.gaze_calibration)
        now_s = landmarks.timestamp_ms / 1000.0
        state = self.predictor.update(landmarks.timestamp_ms, row)
        pointer = palm_centre(landmarks.hand) if landmarks.hand_present else None
        actions = self.engine.update(now_s, row, state, pointer)
        if not draw:
            return None, actions
        self.info.truth = truth
        demo = self.config["demo"]
        canvas = render(image, landmarks, state, self.info, demo["display_height"], demo["panel_width"])
        canvas = np.vstack([status_bar(self.engine, canvas.shape[1], now_s), canvas])
        scale = self.app_config["window"]["scale"]
        if scale != 1.0:
            canvas = cv2.resize(canvas, (int(canvas.shape[1] * scale), int(canvas.shape[0] * scale)))
        return canvas, actions


def pinch_thresholds_for(participant: str | None, app_config: dict[str, Any]) -> tuple[dict[str, PinchThresholds], str]:
    from src.config import project_path

    if participant:
        path = calibration_path(project_path(app_config["paths"]["pinch_calibration"]), participant)
        loaded = load_thresholds(path)
        if loaded is not None:
            return widen(loaded, app_config["pinch"]["min_hysteresis"]), f"pinch calibration of {participant}"
    return default_thresholds(app_config["pinch"]), "DEFAULT pinch thresholds (run src.app.calibrate_pinch)"


def run_loop(runner: AppRunner, stream: Any, show: bool, max_frames: int | None = None,
             commands: Any = None) -> None:
    frames = 0
    was_armed = runner.engine.status.armed
    while max_frames is None or frames < max_frames:
        item = stream.next()
        if item is None:
            break
        image, landmarks, truth = item
        canvas, _ = runner.step(image, landmarks, truth, draw=show)
        frames += 1
        now_s = landmarks.timestamp_ms / 1000.0
        if commands is not None:
            typed = commands.poll()
            if "q" in typed:
                break
            for _ in [line for line in typed if line == ""]:
                runner.engine.toggle(now_s, "Enter in Terminal")
        if show:
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in QUIT_KEYS:
                break
            if key in TOGGLE_KEYS:
                runner.engine.toggle(now_s, "key in app window")
        if runner.engine.status.armed != was_armed:      # tell Terminal, so you can see it worked
            was_armed = runner.engine.status.armed
            print(f"[{now_s:7.1f} s] {runner.engine.status.message}", flush=True)


def print_summary(log: ActionLog, engine: ActionEngine | None = None) -> None:
    counts = Counter(row["event"] for row in log.rows)
    print("\nSession summary:")
    events = ["left_click", "right_click", "scroll", "click_rejected", "scroll_start", "armed", "paused"]
    if engine is not None and engine.pointer is not None:
        events.append("cursor_hold")
    for event in events:
        print(f"  {event:15s} {counts.get(event, 0)}")
    if engine is not None and engine.pointer is not None:
        print(f"  {'cursor moves':15s} {engine.moves}")
    if log.path is not None:
        print(f"Log: {log.path}")


def main() -> int:
    from src.config import load_config, project_path
    from src.demo.live_demo import CameraStream, ReplayStream

    parser = argparse.ArgumentParser(description="Control left click, right click and scroll with gestures.")
    parser.add_argument("--participant", default=None, help="Loads this person's gaze and pinch calibration.")
    parser.add_argument("--live", action="store_true", help="Really click and scroll (default: dry run).")
    parser.add_argument("--replay", default=None, help="Run on a recorded session instead of the webcam (always dry run).")
    parser.add_argument("--fast", action="store_true", help="Replay without real-time pacing.")
    parser.add_argument("--move", action="store_true",
                        help="Also move the cursor with your hand (experimental; default: trackpad).")
    parser.add_argument("--armed", action="store_true", help="Start ARMED instead of paused.")
    parser.add_argument("--camera", type=int, default=None, help="Camera index.")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--app-config", default=None, help="Path to app.yaml.")
    args = parser.parse_args()

    config, app_config = load_config(args.config), load_app_config(args.app_config)
    model_path = project_path(config["demo"]["model_path"])
    if not model_path.exists():
        print(f"Model not found: {model_path}. Train it first:  python -m src.demo.train_demo")
        return 1
    if args.live and args.replay:
        print("--live cannot be combined with --replay.")
        return 1
    bundle = joblib.load(model_path)
    if bundle["synthetic"] and not args.replay:
        print("WARNING: the demo model was trained on SYNTHETIC data; run src.demo.train_demo on real data.")

    try:
        stream = ReplayStream(Path(args.replay), pace=not args.fast) if args.replay else CameraStream(config, args.camera)
    except (RuntimeError, FileNotFoundError) as error:
        print(f"Error: {error}")
        return 1
    participant = args.participant or (stream.participant if args.replay else None)
    gaze_dir = project_path(config["paths"]["calibration"])
    if args.replay and stream.synthetic:
        gaze_dir = project_path(config["synthetic"]["output_root"]) / "calibration"
    gaze_calibration = load_calibration(gaze_dir, participant) if participant else None
    thresholds, source = pinch_thresholds_for(participant, app_config)

    if args.move and "move" not in app_config["enabled_actions"]:
        app_config["enabled_actions"] = [*app_config["enabled_actions"], "move"]
    mode = "live" if args.live else "dry-run"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log = ActionLog(project_path(app_config["paths"]["logs"]) / f"{participant or 'unknown'}_{mode}_{stamp}.csv")
    try:
        backend = PyAutoGuiBackend() if args.live else DryRunBackend()
    except ImportError:
        print("--live needs pyautogui:  pip install pyautogui")
        return 1
    engine = ActionEngine(app_config, thresholds, backend, log, mode, palm_toggle=not args.replay)
    runner = AppRunner(bundle, config, app_config, engine, gaze_calibration)

    print(f"Mode: {mode.upper()}   |   {source}")
    for finger, t in thresholds.items():
        print(f"  {finger}: close < {t.close:.2f}, open > {t.open:.2f}")
    print("Cursor: " + ("moves with your HAND (experimental)" if engine.pointer is not None
                        else "trackpad (add --move to move it with your hand)"))
    if args.live:
        print("=" * 72)
        print("LIVE MODE: gestures will click and scroll where your cursor is.")
        print("The app starts PAUSED: open palm for 1 s, or press Enter here in Terminal, to arm.")
        print("Emergency stop: move the mouse quickly into a screen corner, or Ctrl+C here.")
        print("macOS: allow Terminal in System Settings -> Privacy & Security -> Accessibility.")
        print("=" * 72)
        time.sleep(2)
    if args.replay or args.armed:
        engine.set_armed(True, 0.0, "replay" if args.replay else "--armed")
    commands = TerminalCommands() if sys.stdin.isatty() and not args.replay else None
    if commands is not None:
        print("Controls: Enter = arm/pause   |   q then Enter = quit   (or open palm 1 s to arm/pause)")
        print("Each arm/pause is printed here, e.g. '[  12.3 s] ARMED (Enter in Terminal)'.")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    x, y = app_config["window"]["position"]
    cv2.moveWindow(WINDOW, x, y)
    try:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)   # keep the app above other windows
    except (cv2.error, AttributeError):
        pass
    try:
        run_loop(runner, stream, show=True, commands=commands)
    except KeyboardInterrupt:
        print("\nStopped with Ctrl+C.")
    finally:
        stream.close()
        cv2.destroyAllWindows()
        log.close()
    print_summary(log, engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())

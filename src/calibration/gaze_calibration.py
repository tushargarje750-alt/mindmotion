"""9-point gaze calibration: learn how ONE person's eyes and head map to the screen.

Why calibrate?
--------------
The iris position inside the eye depends on each person's eye shape,
how far they sit from the screen, the camera position and their habit of
turning the head versus moving the eyes. No fixed formula works for
everyone, so each participant looks at 9 known points and we *fit* a
small regression model (see ``gaze_mapping.py``) for that person.

Why only 9 zones, not exact pixels?
-----------------------------------
Webcam gaze is **coarse**. A webcam sees the iris as a handful of pixels,
and a 1-pixel error in iris position is several centimetres on the
screen. Professional eye trackers use infrared cameras very close to the
eyes. So we only ask "which ninth of the screen is the person looking
at?", which a webcam can answer much more reliably.

Procedure
---------
1. **Calibration pass:** a dot appears at each of the 9 zone centers (in a
   random order), for ``dot_seconds`` each. The first ``skip_seconds`` are
   ignored because the eyes are still travelling to the new dot.
2. **Fit** the polynomial mapping on all remaining frames.
3. **Validation pass:** the dots appear again (new random order, shorter).
   We predict where the person looks and report:
   * mean error (distance between predicted point and dot, in screen
     units where 1.0 = full screen width/height), and
   * per-zone accuracy: how often the predicted zone was the dot's zone.

The calibration is saved as ``data/calibration/<participant>.joblib`` and a
readable report as ``<participant>_report.json``.

Run::

    python -m src.calibration.gaze_calibration --participant P01
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from src.calibration.gaze_mapping import fit_gaze_mapping, save_calibration
from src.capture.landmarker import FrameLandmarks
from src.collection.planning import zone_center
from src.collection.screen import (
    GREEN, KEY_SPACE, QUIT_KEYS, RED, WHITE, YELLOW, CollectionScreen,
)
from src.features.face_features import extract_face_features
from src.features.gaze_features import (
    CALIBRATION_INPUT_NAMES,
    extract_gaze_features,
    point_to_zone,
)


# ----------------------------------------------------------------------
# Pure helpers (tested without a camera)
# ----------------------------------------------------------------------


def gaze_inputs(frame: FrameLandmarks, config: dict[str, Any]) -> np.ndarray | None:
    """The 4 calibration inputs for one frame, or ``None`` if gaze is unusable (blink, no face)."""
    face = extract_face_features(
        frame.face, frame.blendshapes, frame.face_matrix,
        frame.image_width, frame.image_height, config["face_features"],
    )
    gaze = extract_gaze_features(
        frame.face, frame.blendshapes, face["face_yaw"], face["face_pitch"],
        frame.image_width, frame.image_height, config["gaze_features"], config["gaze_grid"],
    )
    if gaze["gaze_valid"] < 0.5:
        return None
    return np.array([gaze[name] for name in CALIBRATION_INPUT_NAMES])


def evaluate_calibration(
    model: Any, inputs: np.ndarray, zones: np.ndarray, grid: dict[str, int]
) -> dict[str, Any]:
    """How well the model finds the dots in a validation pass.

    Args:
        model: A fitted gaze mapping.
        inputs: Shape (n, 4) calibration inputs.
        zones: Shape (n,) zone of the dot shown during each frame.
        grid: The ``gaze_grid`` config (rows, cols).
    """
    rows, cols = grid["rows"], grid["cols"]
    targets = np.array([zone_center(int(zone), rows, cols) for zone in zones])
    predicted = model.predict(inputs)
    errors = np.linalg.norm(predicted - targets, axis=1)
    predicted_zones = np.array([point_to_zone(x, y, rows, cols) for x, y in predicted])
    correct = predicted_zones == zones

    per_zone = {}
    for zone in range(rows * cols):
        mask = zones == zone
        per_zone[zone] = float(correct[mask].mean()) if mask.any() else None
    return {
        "mean_error": float(errors.mean()),
        "zone_accuracy": float(correct.mean()),
        "per_zone_accuracy": per_zone,
        "n_samples": int(len(zones)),
    }


def dot_order(n_zones: int, rng: np.random.Generator) -> list[int]:
    """Random order of the dots, so the participant cannot anticipate the next one."""
    order = list(range(n_zones))
    rng.shuffle(order)
    return order


# ----------------------------------------------------------------------
# The on-screen procedure
# ----------------------------------------------------------------------


class CalibrationAborted(Exception):
    """The participant pressed Q."""


def collect_dot_samples(
    screen: CollectionScreen, zones: list[int], seconds: float, skip_seconds: float,
    config: dict[str, Any], title: str,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Show each dot and record calibration inputs while the person looks at it.

    Returns (inputs, zone_per_sample, usable_samples_per_zone).
    """
    grid, radius = config["gaze_grid"], config["calibration"]["dot_radius_px"]
    inputs, labels = [], []
    counts = {zone: 0 for zone in zones}

    for number, zone in enumerate(zones):
        point = zone_center(zone, grid["rows"], grid["cols"])
        start = None
        while True:
            frame = screen.capture()
            start = frame.timestamp_ms if start is None else start
            elapsed = (frame.timestamp_ms - start) / 1000.0
            if elapsed >= seconds:
                break

            if elapsed >= skip_seconds:
                values = gaze_inputs(frame, config)
                if values is not None:
                    inputs.append(values)
                    labels.append(zone)
                    counts[zone] += 1

            canvas = screen.blank()
            # The dot shrinks over time: a moving target keeps attention on it.
            shrink = 1.0 - 0.6 * elapsed / seconds
            screen.circle(canvas, point, int(radius * 2 * shrink), YELLOW)
            screen.circle(canvas, point, 4, (0, 0, 0))
            screen.current_target = point
            screen.text(canvas, f"{title}: dot {number + 1} of {len(zones)}", 0.05, 0.7)
            if screen.show(canvas) in QUIT_KEYS:
                raise CalibrationAborted()

    return np.array(inputs), np.array(labels), counts


def accuracy_color(accuracy: float | None) -> tuple[int, int, int]:
    """Green = good (>= 70%), yellow = so-so (>= 40%), red = poor, white = no data."""
    if accuracy is None:
        return WHITE
    if accuracy >= 0.7:
        return GREEN
    if accuracy >= 0.4:
        return YELLOW
    return RED


def show_report(screen: CollectionScreen, report: dict[str, Any], config: dict[str, Any]) -> None:
    """Draw per-zone accuracy on a 3x3 grid and wait for a key."""
    grid = config["gaze_grid"]
    screen.current_target = None
    while True:
        screen.capture()
        canvas = screen.blank()
        screen.text(canvas, "Calibration finished", 0.08, 1.2)
        screen.text(
            canvas,
            f"zone accuracy {report['zone_accuracy']:.0%}   mean error {report['mean_error']:.3f}",
            0.15, 0.8,
        )
        for zone, accuracy in report["per_zone_accuracy"].items():
            point = zone_center(zone, grid["rows"], grid["cols"])
            label = "--" if accuracy is None else f"{accuracy:.0%}"
            color = accuracy_color(accuracy)
            screen.circle(canvas, point, 50, color, filled=False)
            screen.text_at(canvas, label, point, color)
        screen.text(canvas, "Press any key to continue", 0.95, 0.7)
        key = screen.show(canvas)
        if screen.headless or key >= 0:
            return


def run_calibration(
    screen: CollectionScreen, config: dict[str, Any], rng: np.random.Generator
) -> tuple[Any, dict[str, Any]] | None:
    """Full procedure: instructions -> calibration -> fit -> validation -> report.

    Returns ``(model, report)``, or ``None`` if the participant quit.
    """
    settings, grid = config["calibration"], config["gaze_grid"]
    n_zones = grid["rows"] * grid["cols"]

    key = screen.wait_for_key(
        [
            "Gaze calibration",
            "Sit as you will during recording. Keep your head fairly still.",
            "Follow each yellow dot with your EYES until it disappears.",
            "Press SPACE to start, Q to quit.",
        ],
        accepted={KEY_SPACE} | QUIT_KEYS,
    )
    if key in QUIT_KEYS:
        return None

    try:
        inputs, zones, counts = collect_dot_samples(
            screen, dot_order(n_zones, rng), settings["dot_seconds"],
            settings["skip_seconds"], config, "Calibration",
        )
        if len(inputs) < settings["min_samples_per_dot"] * 3:
            raise RuntimeError(
                "Too few usable frames: is your face visible and well lit? Try again."
            )
        dots = np.array([zone_center(int(zone), grid["rows"], grid["cols"]) for zone in zones])
        model = fit_gaze_mapping(inputs, dots, settings)

        val_inputs, val_zones, _ = collect_dot_samples(
            screen, dot_order(n_zones, rng), settings["validation_dot_seconds"],
            settings["skip_seconds"], config, "Check",
        )
    except CalibrationAborted:
        return None

    report = evaluate_calibration(model, val_inputs, val_zones, grid)
    report["samples_per_zone"] = {int(zone): count for zone, count in counts.items()}
    report["weak_zones"] = [
        int(zone) for zone, count in counts.items() if count < settings["min_samples_per_dot"]
    ]
    show_report(screen, report, config)
    return model, report


def save_calibration_with_report(
    model: Any, report: dict[str, Any], calibration_dir: Path, participant: str
) -> Path:
    path = save_calibration(model, Path(calibration_dir) / f"{participant}.joblib")
    report_path = Path(calibration_dir) / f"{participant}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def print_report(report: dict[str, Any]) -> None:
    """Print the per-zone accuracy as a 3x3 grid in the terminal."""
    print(f"\nZone accuracy: {report['zone_accuracy']:.0%}   mean error: {report['mean_error']:.3f}")
    print("Per-zone accuracy (screen layout):")
    per_zone = report["per_zone_accuracy"]
    for row in range(3):
        cells = []
        for column in range(3):
            value = per_zone[row * 3 + column]
            cells.append("  -- " if value is None else f"{value:5.0%}")
        print("   " + "  ".join(cells))
    if report["weak_zones"]:
        print(f"Warning: few usable frames for zones {report['weak_zones']} (blinks or face lost).")
    print("Rough guide: zone accuracy above ~70% is good for webcam gaze; below ~50%, recalibrate.")


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------


def open_screen(config: dict[str, Any], camera_index: int | None, windowed: bool, title: str):
    """Real camera + MediaPipe + window (imported here so tests never need a model file)."""
    from src.capture.landmarker import MultimodalLandmarker
    from src.collection.screen import CameraSource
    from src.config import mediapipe_model_path

    camera_cfg = config["camera"]
    index = camera_cfg["index"] if camera_index is None else camera_index
    source = CameraSource(index, camera_cfg["width"], camera_cfg["height"])
    landmarker = MultimodalLandmarker(
        mediapipe_model_path(config, "hand"), mediapipe_model_path(config, "face"), config["landmarker"]
    )
    screen = CollectionScreen(config, source, landmarker, title, fullscreen=not windowed)
    return screen, landmarker


def main() -> int:
    from src.collection.recording import is_valid_participant_id
    from src.config import load_config, project_path

    parser = argparse.ArgumentParser(description="Run the 9-point gaze calibration for one participant.")
    parser.add_argument("--participant", default=None, help="Participant id, e.g. P01.")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--camera", type=int, default=None, help="Camera index (default: from config).")
    parser.add_argument("--windowed", action="store_true", help="Use a normal window instead of fullscreen.")
    args = parser.parse_args()

    config = load_config(args.config)
    participant = args.participant or input("Participant id (e.g. P01): ").strip()
    if not is_valid_participant_id(participant):
        print("Participant id must be 1-12 letters/digits, e.g. P01.")
        return 1

    screen, landmarker = open_screen(config, args.camera, args.windowed, "Gaze calibration")
    try:
        result = run_calibration(screen, config, np.random.default_rng())
    except RuntimeError as error:
        print(f"Error: {error}")
        return 1
    finally:
        screen.close()
        landmarker.close()

    if result is None:
        print("Calibration cancelled; nothing saved.")
        return 1
    model, report = result
    path = save_calibration_with_report(model, report, project_path(config["paths"]["calibration"]), participant)
    print_report(report)
    print(f"Saved calibration to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

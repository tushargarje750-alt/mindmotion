"""Live webcam view with hand and face landmarks drawn on top, plus FPS.

Purpose
-------
This is a *sanity check* before any data collection. It answers:

* Does the camera open?
* Are the hand (21 points) and face (478 points, cyan irises) detected
  reliably in your lighting?
* Is the frame rate high enough? Our temporal windows assume roughly
  30 frames per second; much lower FPS means fewer samples per window.

Run::

    python -m src.capture.webcam_test
    python -m src.capture.webcam_test --camera 1      # use another webcam
    python -m src.capture.webcam_test --no-face       # hands only (faster)
    python -m src.capture.webcam_test --features      # also show key features live

Press ``q`` or ``Esc`` to quit.
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from src.capture.drawing import draw_face, draw_hand, draw_text_lines
from src.capture.landmarker import FrameLandmarks, MultimodalLandmarker
from src.config import load_config, mediapipe_model_path
from src.features.frame_features import extract_frame_features

QUIT_KEYS = {ord("q"), 27}  # 27 = Esc


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open the webcam and request a resolution. Raises if it cannot be opened."""
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open camera {index}. Close other apps using the webcam "
            "(Zoom, Teams, browser), or try --camera 1."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return camera


def update_fps(previous_fps: float, frame_seconds: float, smoothing: float) -> float:
    """Exponential moving average of the frame rate.

    The raw FPS of single frames jumps around a lot. An exponential moving
    average blends the new value with the old one:
    ``fps = smoothing * old + (1 - smoothing) * new``.
    """
    if frame_seconds <= 0:
        return previous_fps
    current_fps = 1.0 / frame_seconds
    if previous_fps == 0:
        return current_fps
    return smoothing * previous_fps + (1 - smoothing) * current_fps


def status_lines(frame: FrameLandmarks, fps: float, top_n: int) -> list[str]:
    """Build the text shown in the top-left corner."""
    hand_text = f"yes ({frame.handedness})" if frame.hand_present else "no"
    face_text = "yes" if frame.face_present else "no"
    lines = [f"FPS: {fps:.1f}", f"Hand: {hand_text}", f"Face: {face_text}"]

    if frame.blendshapes and top_n > 0:
        strongest = sorted(frame.blendshapes.items(), key=lambda item: item[1], reverse=True)
        for name, score in strongest[:top_n]:
            lines.append(f"  {name}: {score:.2f}")

    lines.append("Press q to quit")
    return lines


# Features shown by --features: (label, feature name, number format).
# A small, readable selection; the full row has ~200 values.
FEATURE_PANEL: list[tuple[str, str, str]] = [
    ("pinch thumb-index", "hand_pinch_index", ".2f"),
    ("pinch thumb-middle", "hand_pinch_middle", ".2f"),
    ("index angle (deg)", "hand_angle_index", ".0f"),
    ("palm normal z", "hand_palm_normal_z", "+.2f"),
    ("head yaw / pitch", "face_yaw", "+.0f"),
    ("", "face_pitch", "+.0f"),
    ("eye openness L", "face_ear_left", ".2f"),
    ("gaze h / v", "gaze_h", ".2f"),
    ("", "gaze_v", ".2f"),
]


def feature_panel_lines(row: dict[str, float]) -> list[str]:
    """Format a few key features as text lines (pairs with an empty label share a line)."""
    lines: list[str] = []
    for label, name, number_format in FEATURE_PANEL:
        value = format(row[name] + 0.0, number_format)  # "+ 0.0" turns -0.0 into 0.0
        if label == "" and lines:
            lines[-1] += f" / {value}"
        else:
            lines.append(f"{label}: {value}")
    return lines


def run(
    camera_index: int,
    use_hand: bool,
    use_face: bool,
    config_path: str | None,
    show_features: bool = False,
) -> None:
    config = load_config(config_path)
    cam_cfg = config["camera"]
    display_cfg = config["display"]

    hand_model = mediapipe_model_path(config, "hand") if use_hand else None
    face_model = mediapipe_model_path(config, "face") if use_face else None

    camera = open_camera(camera_index, cam_cfg["width"], cam_cfg["height"])
    fps = 0.0
    previous_time = time.perf_counter()

    try:
        with MultimodalLandmarker(hand_model, face_model, config["landmarker"]) as landmarker:
            while True:
                success, frame_bgr = camera.read()
                if not success:
                    print("Camera returned no frame; stopping.")
                    break

                # Detect on the ORIGINAL image: MediaPipe's left/right labels
                # are only correct for un-mirrored input.
                timestamp_ms = int(time.perf_counter() * 1000)
                landmarks = landmarker.process(frame_bgr, timestamp_ms)

                # Mirror only what you SEE; the dots are flipped to match.
                mirror = bool(cam_cfg["mirror"])
                display = cv2.flip(frame_bgr, 1) if mirror else frame_bgr

                if landmarks.face_present:
                    draw_face(display, landmarks.face, display_cfg["face_point_radius"], mirror)
                if landmarks.hand_present:
                    draw_hand(
                        display,
                        landmarks.hand,
                        display_cfg["hand_point_radius"],
                        display_cfg["hand_line_thickness"],
                        mirror,
                    )

                now = time.perf_counter()
                fps = update_fps(fps, now - previous_time, display_cfg["fps_smoothing"])
                previous_time = now

                draw_text_lines(
                    display,
                    status_lines(landmarks, fps, display_cfg["show_top_blendshapes"]),
                )
                if show_features:
                    row = extract_frame_features(landmarks, config)
                    panel_y = display.shape[0] - 28 * len(FEATURE_PANEL) - 10
                    draw_text_lines(
                        display,
                        feature_panel_lines(row),
                        origin=(display_cfg["feature_panel_x"], panel_y),
                    )
                cv2.imshow(display_cfg["window_name"], display)

                if (cv2.waitKey(1) & 0xFF) in QUIT_KEYS:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live webcam test: draws hand and face landmarks and shows FPS."
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument(
        "--camera", type=int, default=None, help="Camera index (default: from config)."
    )
    parser.add_argument("--no-hand", action="store_true", help="Disable hand detection.")
    parser.add_argument("--no-face", action="store_true", help="Disable face detection.")
    parser.add_argument(
        "--features", action="store_true",
        help="Also show key per-frame features (pinch, angles, head pose, gaze).",
    )
    args = parser.parse_args()

    if args.no_hand and args.no_face:
        parser.error("Nothing to detect: you disabled both hand and face.")

    camera_index = args.camera
    if camera_index is None:
        camera_index = load_config(args.config)["camera"]["index"]

    try:
        run(camera_index, not args.no_hand, not args.no_face, args.config, args.features)
    except (RuntimeError, FileNotFoundError) as error:
        print(f"Error: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

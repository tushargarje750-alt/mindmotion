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


def run(camera_index: int, use_hand: bool, use_face: bool, config_path: str | None) -> None:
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

                if cam_cfg["mirror"]:
                    # Flip BEFORE detection so landmarks match what you see,
                    # and MediaPipe's left/right hand labels are correct
                    # (they assume a mirrored, selfie-style image).
                    frame_bgr = cv2.flip(frame_bgr, 1)

                timestamp_ms = int(time.perf_counter() * 1000)
                landmarks = landmarker.process(frame_bgr, timestamp_ms)

                if landmarks.face_present:
                    draw_face(frame_bgr, landmarks.face, display_cfg["face_point_radius"])
                if landmarks.hand_present:
                    draw_hand(
                        frame_bgr,
                        landmarks.hand,
                        display_cfg["hand_point_radius"],
                        display_cfg["hand_line_thickness"],
                    )

                now = time.perf_counter()
                fps = update_fps(fps, now - previous_time, display_cfg["fps_smoothing"])
                previous_time = now

                draw_text_lines(
                    frame_bgr,
                    status_lines(landmarks, fps, display_cfg["show_top_blendshapes"]),
                )
                cv2.imshow(display_cfg["window_name"], frame_bgr)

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
    args = parser.parse_args()

    if args.no_hand and args.no_face:
        parser.error("Nothing to detect: you disabled both hand and face.")

    camera_index = args.camera
    if camera_index is None:
        camera_index = load_config(args.config)["camera"]["index"]

    try:
        run(camera_index, not args.no_hand, not args.no_face, args.config)
    except (RuntimeError, FileNotFoundError) as error:
        print(f"Error: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

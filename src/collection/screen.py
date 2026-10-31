"""Fullscreen window + camera + landmark detection, shared by the Phase 4 apps.

The calibration, prompted recorder and sequence task apps all need the
same things: read a camera frame, detect landmarks, draw instructions on
a fullscreen canvas, and react to key presses. This class bundles them.

Headless mode (for automated tests)
-----------------------------------
With ``headless=True`` nothing is shown on screen and key presses come
from a script. Together with a fake camera, this lets the tests run the
real recording loops without a webcam or a monitor.
"""

from __future__ import annotations

import time
from typing import Any, Protocol

import cv2
import numpy as np

from src.capture.drawing import draw_face, draw_hand
from src.capture.landmarker import FrameLandmarks
from src.collection.planning import zone_center

KEY_SPACE = 32
QUIT_KEYS = {ord("q"), ord("Q"), 27}   # 27 = Esc
REDO_KEYS = {ord("r"), ord("R")}
NO_KEY = -1

BACKGROUND = (35, 30, 30)
WHITE = (245, 245, 245)
GREY = (150, 150, 150)
YELLOW = (0, 215, 255)
GREEN = (80, 200, 80)
RED = (60, 60, 230)
BLUE = (230, 160, 60)


class FrameSource(Protocol):
    """Anything that returns (image, timestamp in ms) - a real camera or a fake one."""

    def read(self) -> tuple[np.ndarray | None, int]: ...

    def close(self) -> None: ...


class Landmarker(Protocol):
    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FrameLandmarks: ...


class CameraSource:
    """The real webcam. Timestamps are milliseconds since the camera was opened."""

    def __init__(self, index: int, width: int, height: int) -> None:
        self._camera = cv2.VideoCapture(index)
        if not self._camera.isOpened():
            raise RuntimeError(
                f"Could not open camera {index}. Close other apps using it, or try --camera 1."
            )
        self._camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._start = time.perf_counter()

    def read(self) -> tuple[np.ndarray | None, int]:
        success, image = self._camera.read()
        timestamp_ms = int((time.perf_counter() - self._start) * 1000)
        return (image if success else None), timestamp_ms

    def close(self) -> None:
        self._camera.release()


class CollectionScreen:
    """Camera + landmarks + a drawing canvas the size of the screen."""

    def __init__(
        self,
        config: dict[str, Any],
        source: FrameSource,
        landmarker: Landmarker,
        window_name: str,
        fullscreen: bool = True,
        headless: bool = False,
        scripted_keys: dict[int, int] | None = None,
    ) -> None:
        self.config = config
        self.width = config["screen"]["width"]
        self.height = config["screen"]["height"]
        self.source = source
        self.landmarker = landmarker
        self.window_name = window_name
        self.headless = headless
        self.scripted_keys = scripted_keys or {}
        self.show_count = 0
        # Where the participant is asked to look (normalized), or None.
        # The apps set this; the simulated participant in the tests reads it.
        self.current_target: tuple[float, float] | None = None
        self.last_image: np.ndarray | None = None
        self.last_landmarks: FrameLandmarks | None = None

        if not headless:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            if fullscreen:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # ------------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------------

    def capture(self) -> FrameLandmarks:
        """Read one camera frame and detect its landmarks."""
        image, timestamp_ms = self.source.read()
        if image is None:
            raise RuntimeError("The camera stopped delivering frames.")
        landmarks = self.landmarker.process(image, timestamp_ms)
        self.last_image, self.last_landmarks = image, landmarks
        return landmarks

    # ------------------------------------------------------------------
    # Drawing helpers (all positions are fractions of the screen, 0..1)
    # ------------------------------------------------------------------

    def blank(self) -> np.ndarray:
        canvas = np.empty((self.height, self.width, 3), dtype=np.uint8)
        canvas[:] = BACKGROUND
        return canvas

    def text(
        self, canvas: np.ndarray, message: str, y: float,
        scale: float = 1.0, color: tuple[int, int, int] = WHITE, thickness: int = 2,
    ) -> None:
        """Write ``message`` centered horizontally at height ``y``."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_width, _), _ = cv2.getTextSize(message, font, scale, thickness)
        x = max(10, (self.width - text_width) // 2)
        cv2.putText(canvas, message, (x, int(y * self.height)), font, scale, color, thickness, cv2.LINE_AA)

    def text_at(
        self, canvas: np.ndarray, message: str, point: tuple[float, float],
        color: tuple[int, int, int] = WHITE, scale: float = 0.9,
    ) -> None:
        """Write ``message`` centered on a screen point."""
        font, thickness = cv2.FONT_HERSHEY_SIMPLEX, 2
        (text_width, text_height), _ = cv2.getTextSize(message, font, scale, thickness)
        x = int(point[0] * self.width) - text_width // 2
        y = int(point[1] * self.height) + text_height // 2
        cv2.putText(canvas, message, (x, y), font, scale, color, thickness, cv2.LINE_AA)

    def circle(
        self, canvas: np.ndarray, point: tuple[float, float], radius: int,
        color: tuple[int, int, int], filled: bool = True,
    ) -> None:
        center = (int(point[0] * self.width), int(point[1] * self.height))
        cv2.circle(canvas, center, max(1, radius), color, -1 if filled else 4, cv2.LINE_AA)

    def target(self, canvas: np.ndarray, zone: int, color: tuple[int, int, int], filled: bool) -> None:
        """Draw the target circle in a zone and remember it as the look-at point."""
        grid = self.config["gaze_grid"]
        point = zone_center(zone, grid["rows"], grid["cols"])
        self.circle(canvas, point, self.config["collection"]["target_radius_px"], color, filled)
        self.current_target = point

    def progress(self, canvas: np.ndarray, fraction: float, color: tuple[int, int, int] = GREEN) -> None:
        """A thin bar along the bottom edge showing how much time has passed."""
        bar_height = 12
        width = int(np.clip(fraction, 0, 1) * self.width)
        cv2.rectangle(canvas, (0, self.height - bar_height), (width, self.height), color, -1)

    def preview(self, canvas: np.ndarray) -> None:
        """Small mirrored camera view at the bottom, with detection status.

        It helps the participant stay in frame. It is centered on the border
        between the bottom-left and bottom-middle zones, where no target
        circle is ever drawn, so it never hides a target. Participants
        should not stare at it during trials.
        """
        if not self.config["collection"]["show_preview"] or self.last_image is None:
            return
        image = cv2.flip(self.last_image, 1)
        landmarks = self.last_landmarks
        if landmarks is not None:
            if landmarks.face_present:
                draw_face(image, landmarks.face, 1, mirror=True)
            if landmarks.hand_present:
                draw_hand(image, landmarks.hand, 4, 2, mirror=True)
        preview_width = self.config["collection"]["preview_width_px"]
        preview_height = int(image.shape[0] * preview_width / image.shape[1])
        small = cv2.resize(image, (preview_width, preview_height))
        columns = self.config["gaze_grid"]["cols"]
        left = max(0, int(self.width / columns - preview_width / 2))
        top = max(0, self.height - preview_height - 24)   # stays above the progress bar
        small = small[: self.height - top, : self.width - left]
        canvas[top:top + small.shape[0], left:left + small.shape[1]] = small

        hand_ok = landmarks is not None and landmarks.hand_present
        face_ok = landmarks is not None and landmarks.face_present
        status = f"hand {'OK' if hand_ok else '--'}   face {'OK' if face_ok else '--'}"
        color = GREEN if (hand_ok and face_ok) else YELLOW
        cv2.putText(canvas, status, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Showing and keys
    # ------------------------------------------------------------------

    def show(self, canvas: np.ndarray) -> int:
        """Display the canvas and return the key pressed (or -1 for none)."""
        self.show_count += 1
        if self.headless:
            return self.scripted_keys.get(self.show_count, NO_KEY)
        cv2.imshow(self.window_name, canvas)
        key = cv2.waitKey(1)
        return NO_KEY if key == -1 else key & 0xFF

    def wait_for_key(self, lines: list[str], accepted: set[int]) -> int:
        """Show a message screen (with live preview) until one of ``accepted`` is pressed."""
        self.current_target = None
        while True:
            self.capture()
            canvas = self.blank()
            for number, line in enumerate(lines):
                scale = 1.3 if number == 0 else 0.8
                self.text(canvas, line, 0.3 + 0.08 * number, scale, WHITE if number == 0 else GREY)
            self.preview(canvas)
            key = self.show(canvas)
            if self.headless and key == NO_KEY:
                return KEY_SPACE  # tests: "press space" unless a key is scripted
            if key in accepted:
                return key

    def close(self) -> None:
        self.source.close()
        if not self.headless:
            cv2.destroyAllWindows()

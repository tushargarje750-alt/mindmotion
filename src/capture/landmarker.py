"""Run MediaPipe's hand and face landmarkers on webcam frames.

What is a "landmark"?
---------------------
A landmark is one named point on the body, e.g. "tip of the index finger" or
"left corner of the left eye". MediaPipe gives each landmark as (x, y, z):

* ``x`` and ``y`` are *normalized* image coordinates in the range 0..1
  (0 = left/top edge of the image, 1 = right/bottom edge). Normalized means
  the numbers do not depend on the camera resolution.
* ``z`` is a relative depth: smaller (more negative) = closer to the camera.
  It is less accurate than x and y.

Why wrap MediaPipe?
-------------------
The rest of the project should not care about MediaPipe's own result
objects. This module converts every video frame into ONE simple
:class:`FrameLandmarks` object holding plain NumPy arrays. Feature
extraction (Phase 2), recording (Phase 4) and the live demo (Phase 8) all
consume that object. If MediaPipe's API changes, only this file changes.

"VIDEO" running mode
--------------------
MediaPipe can process single images, video, or a live stream. We use VIDEO
mode: each frame is processed *synchronously* together with a timestamp.
The detector then uses the previous frame to *track* the hand/face instead
of searching the whole image again, which is faster and steadier.
Timestamps must strictly increase from frame to frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# Number of points each MediaPipe model returns.
NUM_HAND_LANDMARKS = 21
NUM_FACE_LANDMARKS = 478  # 468 face-mesh points + 10 iris points (468..477)


@dataclass
class FrameLandmarks:
    """Everything detected in one video frame, as plain NumPy data.

    Attributes:
        timestamp_ms: Time of the frame in milliseconds.
        image_width: Frame width in pixels (to convert normalized coords to pixels).
        image_height: Frame height in pixels.
        hand: Array of shape (21, 3) with (x, y, z) per hand landmark,
            or ``None`` when no hand was detected.
        handedness: ``"Left"`` or ``"Right"`` (as seen in a mirrored image),
            or ``None`` when no hand was detected.
        face: Array of shape (478, 3) with (x, y, z) per face landmark,
            or ``None`` when no face was detected.
        blendshapes: Facial-expression scores, e.g. ``{"browInnerUp": 0.7}``.
            Each score is 0..1. Empty when no face was detected.
        face_matrix: 4x4 transformation matrix describing head position and
            rotation (used for yaw/pitch/roll in Phase 2), or ``None``.
    """

    timestamp_ms: int
    image_width: int
    image_height: int
    hand: np.ndarray | None = None
    handedness: str | None = None
    face: np.ndarray | None = None
    blendshapes: dict[str, float] = field(default_factory=dict)
    face_matrix: np.ndarray | None = None

    @property
    def hand_present(self) -> bool:
        """True if a hand was detected in this frame."""
        return self.hand is not None

    @property
    def face_present(self) -> bool:
        """True if a face was detected in this frame."""
        return self.face is not None


# ----------------------------------------------------------------------
# Conversion helpers: MediaPipe result objects -> NumPy arrays.
# They are separate, small functions so they can be unit-tested without
# a camera or a model file.
# ----------------------------------------------------------------------


def landmarks_to_array(landmarks: list[Any]) -> np.ndarray:
    """Convert a list of MediaPipe landmarks (objects with .x .y .z) to an (N, 3) array."""
    rows = [[point.x, point.y, point.z] for point in landmarks]
    return np.array(rows, dtype=np.float32)


def parse_hand_result(
    result: Any, swap_label: bool = False
) -> tuple[np.ndarray | None, str | None]:
    """Extract the first hand's landmarks and its handedness label.

    Args:
        result: MediaPipe's HandLandmarkerResult.
        swap_label: If True, turn "Left" into "Right" and vice versa
            (a safety switch in case labels come out inverted on some setup).

    Returns ``(None, None)`` when no hand is in the result.
    """
    if result is None or not result.hand_landmarks:
        return None, None

    hand_array = landmarks_to_array(result.hand_landmarks[0])

    handedness = None
    if result.handedness and result.handedness[0]:
        handedness = result.handedness[0][0].category_name
        if swap_label:
            handedness = {"Left": "Right", "Right": "Left"}.get(handedness, handedness)
    return hand_array, handedness


def parse_face_result(
    result: Any,
) -> tuple[np.ndarray | None, dict[str, float], np.ndarray | None]:
    """Extract face landmarks, blendshape scores and the head-pose matrix.

    Returns ``(None, {}, None)`` when no face is in the result.
    """
    if result is None or not result.face_landmarks:
        return None, {}, None

    face_array = landmarks_to_array(result.face_landmarks[0])

    blendshapes: dict[str, float] = {}
    if result.face_blendshapes:
        for category in result.face_blendshapes[0]:
            # MediaPipe includes a "_neutral" entry that carries no information.
            if category.category_name.startswith("_"):
                continue
            blendshapes[category.category_name] = float(category.score)

    face_matrix = None
    if result.facial_transformation_matrixes:
        face_matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float32)

    return face_array, blendshapes, face_matrix


# ----------------------------------------------------------------------
# The main wrapper class
# ----------------------------------------------------------------------


class MultimodalLandmarker:
    """Runs the hand and face landmarkers together on each frame.

    Use it as a context manager so the models are always closed::

        with MultimodalLandmarker(hand_model, face_model, cfg["landmarker"]) as lm:
            frame_landmarks = lm.process(frame_bgr, timestamp_ms)
    """

    def __init__(
        self,
        hand_model_path: Path | None,
        face_model_path: Path | None,
        settings: dict[str, Any],
    ) -> None:
        """Create the detectors.

        Args:
            hand_model_path: Path to ``hand_landmarker.task``; ``None`` disables hands.
            face_model_path: Path to ``face_landmarker.task``; ``None`` disables the face.
            settings: The ``landmarker`` section of ``config.yaml``.
        """
        self._hand_detector = None
        self._face_detector = None
        self._last_timestamp_ms = -1
        self._swap_handedness = bool(
            settings.get("hand", {}).get("swap_handedness_label", False)
        )

        if hand_model_path is not None:
            self._hand_detector = self._create_hand_detector(hand_model_path, settings["hand"])
        if face_model_path is not None:
            self._face_detector = self._create_face_detector(face_model_path, settings["face"])

    @staticmethod
    def _check_model_file(model_path: Path) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                "Run:  python -m scripts.download_models"
            )

    def _create_hand_detector(self, model_path: Path, hand_cfg: dict[str, Any]):
        self._check_model_file(model_path)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=hand_cfg["num_hands"],
            min_hand_detection_confidence=hand_cfg["min_detection_confidence"],
            min_hand_presence_confidence=hand_cfg["min_presence_confidence"],
            min_tracking_confidence=hand_cfg["min_tracking_confidence"],
        )
        return vision.HandLandmarker.create_from_options(options)

    def _create_face_detector(self, model_path: Path, face_cfg: dict[str, Any]):
        self._check_model_file(model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=face_cfg["num_faces"],
            min_face_detection_confidence=face_cfg["min_detection_confidence"],
            min_face_presence_confidence=face_cfg["min_presence_confidence"],
            min_tracking_confidence=face_cfg["min_tracking_confidence"],
            output_face_blendshapes=face_cfg["output_blendshapes"],
            output_facial_transformation_matrixes=face_cfg["output_transformation_matrix"],
        )
        return vision.FaceLandmarker.create_from_options(options)

    def _next_timestamp(self, timestamp_ms: int) -> int:
        """Guarantee strictly increasing timestamps (required by VIDEO mode)."""
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        return timestamp_ms

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FrameLandmarks:
        """Detect hand and face landmarks in one frame.

        Args:
            frame_bgr: Image from OpenCV (OpenCV uses BGR colour order).
                Pass the ORIGINAL camera image, not a mirrored one:
                MediaPipe's "Left"/"Right" hand labels and its left/right
                blendshapes are only correct for un-mirrored images.
            timestamp_ms: Time of the frame in milliseconds.

        Returns:
            A :class:`FrameLandmarks` with whatever was detected.
        """
        timestamp_ms = self._next_timestamp(timestamp_ms)
        height, width = frame_bgr.shape[:2]

        # MediaPipe expects RGB colour order, OpenCV gives BGR -> convert.
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        frame = FrameLandmarks(
            timestamp_ms=timestamp_ms, image_width=width, image_height=height
        )

        if self._hand_detector is not None:
            hand_result = self._hand_detector.detect_for_video(mp_image, timestamp_ms)
            frame.hand, frame.handedness = parse_hand_result(
                hand_result, swap_label=self._swap_handedness
            )

        if self._face_detector is not None:
            face_result = self._face_detector.detect_for_video(mp_image, timestamp_ms)
            frame.face, frame.blendshapes, frame.face_matrix = parse_face_result(face_result)

        return frame

    def close(self) -> None:
        """Release the models' resources."""
        for detector in (self._hand_detector, self._face_detector):
            if detector is not None:
                detector.close()
        self._hand_detector = None
        self._face_detector = None

    def __enter__(self) -> "MultimodalLandmarker":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

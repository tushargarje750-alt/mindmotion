"""Per-frame face features: expressions, head pose, eye and mouth openness.

Three kinds of face information
-------------------------------
1. **Blendshapes** (51 scores, 0..1). MediaPipe's face model directly
   estimates expression "muscles", e.g. ``browInnerUp`` (raised inner
   brows, typical when confused) or ``browDownLeft`` (frowning). These are
   already excellent features, so we use them as they are.
   (MediaPipe lists 52, but the first one, ``_neutral``, carries no
   information and is dropped.)
2. **Head pose** (yaw, pitch, roll in degrees) from the 4x4 facial
   transformation matrix. A head *shake* (cancel) is yaw oscillating, a
   *nod* (click confirmation) is pitch oscillating. The oscillation itself
   is measured over time in Phase 3; here we only get the angle per frame.
3. **Aspect ratios** computed from landmark geometry: how open each eye and
   the mouth are. These are classic hand-crafted features (the "eye aspect
   ratio" is widely used for blink detection).

Left/right naming: ``left`` and ``right`` always mean the *person's own*
left and right, which is MediaPipe's convention for un-mirrored images.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# ----------------------------------------------------------------------
# The 51 informative MediaPipe blendshapes, in MediaPipe's order.
# ----------------------------------------------------------------------
BLENDSHAPE_NAMES: list[str] = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
    "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]

# ----------------------------------------------------------------------
# Face-mesh landmark indices (fixed by MediaPipe's face model)
# ----------------------------------------------------------------------
# Six points per eye for the eye aspect ratio, in the order
# (corner, upper, upper, corner, lower, lower):
#
#        p2   p3
#   p1            p4
#        p6   p5
RIGHT_EYE_EAR = (33, 160, 158, 133, 153, 144)   # person's right eye
LEFT_EYE_EAR = (362, 385, 387, 263, 373, 380)   # person's left eye

MOUTH_LEFT_CORNER = 61
MOUTH_RIGHT_CORNER = 291
UPPER_LIP_INNER = 13
LOWER_LIP_INNER = 14


def face_feature_names() -> list[str]:
    """Names of all face features, in a fixed order (all start with ``face_``)."""
    names = [f"face_bs_{name}" for name in BLENDSHAPE_NAMES]
    names += ["face_yaw", "face_pitch", "face_roll"]
    names += ["face_ear_left", "face_ear_right", "face_mar"]
    names += ["face_present"]
    return names


# ----------------------------------------------------------------------
# Head pose
# ----------------------------------------------------------------------


def head_pose_from_matrix(matrix: np.ndarray) -> tuple[float, float, float]:
    """Convert the 4x4 facial transformation matrix into yaw, pitch, roll (degrees).

    The top-left 3x3 block of the matrix is a *rotation matrix* R: it tells
    how the head is turned relative to looking straight at the camera.
    We split R into three simple rotations (Euler angles):

    * **yaw**   - turning the head left/right ("no" shake), around the y axis
    * **pitch** - tilting the head up/down ("yes" nod), around the x axis
    * **roll**  - tilting the head sideways towards a shoulder, around z

    The decomposition assumes ``R = Rz(roll) @ Ry(yaw) @ Rx(pitch)``.
    The matrix may also contain a scale factor (face size), so each column
    is first divided by its length.

    The exact sign (is "left" positive or negative?) depends on the camera
    setup. That does not matter for classification: what matters is that
    the same movement always gives the same numbers.
    """
    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    column_lengths = np.linalg.norm(rotation, axis=0)
    column_lengths[column_lengths == 0] = 1.0
    rotation = rotation / column_lengths

    pitch = np.arctan2(rotation[2, 1], rotation[2, 2])
    yaw = np.arctan2(-rotation[2, 0], np.hypot(rotation[2, 1], rotation[2, 2]))
    roll = np.arctan2(rotation[1, 0], rotation[0, 0])
    return float(np.degrees(yaw)), float(np.degrees(pitch)), float(np.degrees(roll))


# ----------------------------------------------------------------------
# Eye and mouth aspect ratios
# ----------------------------------------------------------------------


def face_points_2d(face: np.ndarray, image_width: int, image_height: int) -> np.ndarray:
    """x, y of all face points in pixel units (same unit on both axes).

    Same reason as for the hand: MediaPipe's x and y are scaled by
    different image dimensions, which would distort ratios.
    """
    points = face[:, :2].astype(np.float64).copy()
    points[:, 0] *= image_width
    points[:, 1] *= image_height
    return points


def eye_aspect_ratio(points: np.ndarray, indices: tuple[int, ...], min_width: float) -> float:
    """Eye height divided by eye width.

    ``EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)``

    About 0.25-0.35 for an open eye and close to 0 when the eye is closed.
    Dividing by the eye width makes the value independent of face size.
    """
    p1, p2, p3, p4, p5, p6 = (points[i] for i in indices)
    width = np.linalg.norm(p1 - p4)
    if width < min_width:
        return 0.0
    height = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    return float(height / (2.0 * width))


def mouth_aspect_ratio(points: np.ndarray, min_width: float) -> float:
    """Mouth opening (inner lips) divided by mouth width."""
    width = np.linalg.norm(points[MOUTH_LEFT_CORNER] - points[MOUTH_RIGHT_CORNER])
    if width < min_width:
        return 0.0
    opening = np.linalg.norm(points[UPPER_LIP_INNER] - points[LOWER_LIP_INNER])
    return float(opening / width)


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------


def empty_face_features() -> dict[str, float]:
    """All face features set to 0 with ``face_present = 0``."""
    return {name: 0.0 for name in face_feature_names()}


def extract_face_features(
    face: np.ndarray | None,
    blendshapes: dict[str, float],
    face_matrix: np.ndarray | None,
    image_width: int,
    image_height: int,
    settings: dict[str, Any],
) -> dict[str, float]:
    """Compute all per-frame face features.

    Args:
        face: (478, 3) landmarks or ``None`` if no face was detected.
        blendshapes: ``{name: score}`` from the landmarker.
        face_matrix: 4x4 transformation matrix or ``None``.
        image_width: Frame width in pixels.
        image_height: Frame height in pixels.
        settings: The ``face_features`` section of config.yaml.

    Returns:
        A dict with every name from :func:`face_feature_names`.
    """
    features = empty_face_features()
    if face is None:
        return features

    for name in BLENDSHAPE_NAMES:
        features[f"face_bs_{name}"] = float(blendshapes.get(name, 0.0))

    if face_matrix is not None:
        yaw, pitch, roll = head_pose_from_matrix(face_matrix)
        features["face_yaw"] = yaw
        features["face_pitch"] = pitch
        features["face_roll"] = roll

    points = face_points_2d(face, image_width, image_height)
    min_width = settings["min_eye_width"]
    features["face_ear_left"] = eye_aspect_ratio(points, LEFT_EYE_EAR, min_width)
    features["face_ear_right"] = eye_aspect_ratio(points, RIGHT_EYE_EAR, min_width)
    features["face_mar"] = mouth_aspect_ratio(points, min_width)

    features["face_present"] = 1.0
    return features

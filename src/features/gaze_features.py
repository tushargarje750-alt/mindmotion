"""Per-frame gaze features: where is the person looking?

How webcam gaze estimation works here
-------------------------------------
MediaPipe's face model includes 10 iris landmarks (468-477). The *center*
of each iris is landmark 468 (person's right eye) and 473 (person's left
eye). When you look to the side, the iris moves towards one eye corner;
when you look up or down, it moves towards a lid. So we measure:

* **horizontal gaze ratio** = position of the iris center between the two
  eye corners (0 = at one corner, 1 = at the other),
* **vertical gaze ratio** = position between the upper and lower lid.

These ratios do not depend on face size or position in the image.

But eyes are only half the story: you can look at the right side of the
screen by turning your *eyes* or by turning your *head*. That is why gaze
features include head yaw and pitch, and why the screen position is only
estimated after a per-person *calibration* (Phase 4), which learns how one
person's eye + head numbers map onto their screen.

Direction convention: all horizontal values are from the *user's* point of
view, so a larger ``gaze_h`` means looking more towards the right side of
the screen, whether or not the video is shown mirrored.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

# ----------------------------------------------------------------------
# Landmark indices (fixed by MediaPipe's face model)
# ----------------------------------------------------------------------
RIGHT_IRIS_CENTER = 468   # person's right eye (iris ring: 469-472)
LEFT_IRIS_CENTER = 473    # person's left eye  (iris ring: 474-477)

# Corners listed so that both eyes run in the same image direction
# (from the image's left side to its right side in the un-mirrored camera image).
RIGHT_EYE_CORNERS = (33, 133)    # outer corner, inner corner
LEFT_EYE_CORNERS = (362, 263)    # inner corner, outer corner
RIGHT_EYE_LIDS = (159, 145)      # upper lid, lower lid
LEFT_EYE_LIDS = (386, 374)

UNKNOWN_ZONE = -1  # used when no valid gaze is available

# The 4 numbers a calibration model receives, in this order (see Phase 4).
CALIBRATION_INPUT_NAMES = ["gaze_h", "gaze_v", "gaze_head_yaw", "gaze_head_pitch"]


class CalibrationModel(Protocol):
    """Anything with an sklearn-style ``predict`` works as a calibration.

    ``predict`` receives an array of shape (n, 4) with the values named in
    ``CALIBRATION_INPUT_NAMES`` and returns shape (n, 2): screen x and y,
    each normalized to 0..1.
    """

    def predict(self, inputs: np.ndarray) -> np.ndarray: ...


def gaze_feature_names() -> list[str]:
    """Names of all gaze features, in a fixed order (all start with ``gaze_``)."""
    return [
        "gaze_h_left", "gaze_v_left",
        "gaze_h_right", "gaze_v_right",
        "gaze_h", "gaze_v",
        "gaze_head_yaw", "gaze_head_pitch",
        "gaze_screen_x", "gaze_screen_y", "gaze_zone",
        "gaze_calibrated", "gaze_valid",
    ]


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------


def position_along(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """Where ``point`` lies along the line from ``start`` to ``end``.

    Uses a *projection*: 0.0 = at ``start``, 1.0 = at ``end``, 0.5 = halfway.
    Projection (rather than comparing only x or only y) still works when
    the head is slightly tilted.
    """
    direction = end - start
    length_squared = float(np.dot(direction, direction))
    if length_squared == 0:
        return 0.5
    return float(np.dot(point - start, direction) / length_squared)


def eye_gaze_ratios(
    points: np.ndarray,
    iris_center: int,
    corners: tuple[int, int],
    lids: tuple[int, int],
) -> tuple[float, float]:
    """Horizontal and vertical gaze ratio for one eye, from the user's point of view.

    The camera sees the user like a person standing opposite them: when
    the user looks to *their* right, the iris moves to the *left* side of
    the camera image. ``1 - ratio`` flips this, so a larger value means
    looking more towards the right side of the screen.
    """
    iris = points[iris_center]
    raw_horizontal = position_along(iris, points[corners[0]], points[corners[1]])
    horizontal = 1.0 - raw_horizontal
    vertical = position_along(iris, points[lids[0]], points[lids[1]])  # 0 = up, 1 = down
    return horizontal, vertical


def point_to_zone(x: float, y: float, rows: int, cols: int) -> int:
    """Map a normalized screen point (0..1, 0..1) to a zone number.

    Zones are numbered left-to-right, top-to-bottom. For a 3x3 grid::

        0 1 2
        3 4 5
        6 7 8

    Points outside the screen are clamped to the nearest edge zone.
    """
    column = int(np.clip(x, 0.0, 1.0) * cols)
    row = int(np.clip(y, 0.0, 1.0) * rows)
    column = min(column, cols - 1)  # x == 1.0 belongs to the last column
    row = min(row, rows - 1)
    return row * cols + column


def is_blinking(blendshapes: dict[str, float], threshold: float) -> bool:
    """True if either eye is (mostly) closed: iris position is meaningless then."""
    left = blendshapes.get("eyeBlinkLeft", 0.0)
    right = blendshapes.get("eyeBlinkRight", 0.0)
    return max(left, right) > threshold


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------


def empty_gaze_features() -> dict[str, float]:
    """All gaze features 0, zone unknown, ``gaze_valid = 0``."""
    features = {name: 0.0 for name in gaze_feature_names()}
    features["gaze_zone"] = float(UNKNOWN_ZONE)
    return features


def extract_gaze_features(
    face: np.ndarray | None,
    blendshapes: dict[str, float],
    head_yaw: float,
    head_pitch: float,
    image_width: int,
    image_height: int,
    settings: dict[str, Any],
    grid: dict[str, int],
    calibration: CalibrationModel | None = None,
) -> dict[str, float]:
    """Compute all per-frame gaze features.

    Args:
        face: (478, 3) face landmarks, or ``None``.
        blendshapes: Expression scores (used to detect blinks).
        head_yaw: Head yaw in degrees (from the face features).
        head_pitch: Head pitch in degrees.
        image_width: Frame width in pixels.
        image_height: Frame height in pixels.
        settings: The ``gaze_features`` section of config.yaml.
        grid: The ``gaze_grid`` section of config.yaml (rows, cols).
        calibration: This participant's calibration model, or ``None``
            before calibration exists. Without it, screen x/y stay 0 and
            the zone stays unknown (-1).

    Returns:
        A dict with every name from :func:`gaze_feature_names`.
    """
    features = empty_gaze_features()
    if face is None or len(face) <= LEFT_IRIS_CENTER:
        return features  # no face, or a face model without iris points
    if is_blinking(blendshapes, settings["blink_threshold"]):
        return features

    points = face[:, :2].astype(np.float64).copy()
    points[:, 0] *= image_width
    points[:, 1] *= image_height

    h_right, v_right = eye_gaze_ratios(points, RIGHT_IRIS_CENTER, RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS)
    h_left, v_left = eye_gaze_ratios(points, LEFT_IRIS_CENTER, LEFT_EYE_CORNERS, LEFT_EYE_LIDS)

    features["gaze_h_left"] = h_left
    features["gaze_v_left"] = v_left
    features["gaze_h_right"] = h_right
    features["gaze_v_right"] = v_right
    # Averaging both eyes cancels part of the random noise of each eye.
    features["gaze_h"] = (h_left + h_right) / 2.0
    features["gaze_v"] = (v_left + v_right) / 2.0
    # Copied here so the "gaze only" experiment also knows the head direction.
    features["gaze_head_yaw"] = head_yaw
    features["gaze_head_pitch"] = head_pitch

    if calibration is not None:
        inputs = np.array([[features[name] for name in CALIBRATION_INPUT_NAMES]])
        screen_x, screen_y = calibration.predict(inputs)[0]
        features["gaze_screen_x"] = float(screen_x)
        features["gaze_screen_y"] = float(screen_y)
        features["gaze_zone"] = float(
            point_to_zone(screen_x, screen_y, grid["rows"], grid["cols"])
        )
        features["gaze_calibrated"] = 1.0

    features["gaze_valid"] = 1.0
    return features

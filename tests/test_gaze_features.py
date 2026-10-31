"""Tests for gaze features with a hand-crafted pair of eyes."""

import numpy as np
import pytest

from src.config import load_config
from src.features.gaze_features import (
    LEFT_EYE_CORNERS,
    LEFT_EYE_LIDS,
    LEFT_IRIS_CENTER,
    RIGHT_EYE_CORNERS,
    RIGHT_EYE_LIDS,
    RIGHT_IRIS_CENTER,
    UNKNOWN_ZONE,
    extract_gaze_features,
    gaze_feature_names,
    point_to_zone,
)

WIDTH, HEIGHT = 1280, 720
CONFIG = load_config()
SETTINGS = CONFIG["gaze_features"]
GRID = CONFIG["gaze_grid"]


def make_face(iris_offset_px=(0.0, 0.0)) -> np.ndarray:
    """Two 30 px wide, 10 px tall eyes; both irises shifted by ``iris_offset_px``.

    Offsets are in camera-image pixels: negative x = towards the image's
    left = towards the user's RIGHT (the camera faces the user).
    """
    pixels = np.zeros((478, 2))
    eyes = [
        (RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS, RIGHT_IRIS_CENTER, 500),
        (LEFT_EYE_CORNERS, LEFT_EYE_LIDS, LEFT_IRIS_CENTER, 600),
    ]
    for (corner_a, corner_b), (upper, lower), iris, left_x in eyes:
        pixels[corner_a] = (left_x, 300)
        pixels[corner_b] = (left_x + 30, 300)
        pixels[upper] = (left_x + 15, 295)
        pixels[lower] = (left_x + 15, 305)
        pixels[iris] = (left_x + 15 + iris_offset_px[0], 300 + iris_offset_px[1])

    face = np.zeros((478, 3), dtype=np.float32)
    face[:, 0] = pixels[:, 0] / WIDTH
    face[:, 1] = pixels[:, 1] / HEIGHT
    return face


class FakeCalibration:
    """Pretends to be a trained calibration: always predicts the same point."""

    def __init__(self, x: float, y: float) -> None:
        self.point = np.array([[x, y]])
        self.received = None

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        self.received = inputs
        return self.point


def extract(face, blendshapes=None, yaw=0.0, pitch=0.0, calibration=None):
    return extract_gaze_features(
        face, blendshapes or {}, yaw, pitch, WIDTH, HEIGHT, SETTINGS, GRID, calibration
    )


# ----------------------------------------------------------------------


def test_feature_names() -> None:
    names = gaze_feature_names()
    assert len(names) == len(set(names))
    assert all(name.startswith("gaze_") for name in names)


def test_centered_iris_gives_half_ratios() -> None:
    result = extract(make_face())
    assert result["gaze_h"] == pytest.approx(0.5)
    assert result["gaze_v"] == pytest.approx(0.5)
    assert result["gaze_valid"] == 1.0


def test_looking_right_increases_horizontal_ratio() -> None:
    # Iris 6 px towards the image's left = the user looks to THEIR right.
    result = extract(make_face(iris_offset_px=(-6, 0)))
    assert result["gaze_h"] == pytest.approx(0.5 + 6 / 30)
    assert result["gaze_h_left"] == pytest.approx(result["gaze_h_right"])


def test_looking_down_increases_vertical_ratio() -> None:
    result = extract(make_face(iris_offset_px=(0, 3)))
    assert result["gaze_v"] == pytest.approx(0.5 + 3 / 10)


def test_head_pose_is_copied() -> None:
    result = extract(make_face(), yaw=12.0, pitch=-4.0)
    assert result["gaze_head_yaw"] == 12.0
    assert result["gaze_head_pitch"] == -4.0


def test_blinking_makes_gaze_invalid() -> None:
    result = extract(make_face(), blendshapes={"eyeBlinkLeft": 0.9})
    assert result["gaze_valid"] == 0.0
    assert result["gaze_zone"] == UNKNOWN_ZONE


def test_no_face_is_invalid() -> None:
    result = extract(None)
    assert result["gaze_valid"] == 0.0
    assert result["gaze_zone"] == UNKNOWN_ZONE


def test_without_calibration_zone_is_unknown() -> None:
    result = extract(make_face())
    assert result["gaze_calibrated"] == 0.0
    assert result["gaze_zone"] == UNKNOWN_ZONE


def test_with_calibration_screen_point_and_zone() -> None:
    calibration = FakeCalibration(0.9, 0.1)  # top-right corner of the screen
    result = extract(make_face(), yaw=3.0, pitch=1.0, calibration=calibration)
    assert result["gaze_screen_x"] == pytest.approx(0.9)
    assert result["gaze_screen_y"] == pytest.approx(0.1)
    assert result["gaze_zone"] == 2
    assert result["gaze_calibrated"] == 1.0
    # The calibration receives [gaze_h, gaze_v, head_yaw, head_pitch].
    assert calibration.received.shape == (1, 4)
    assert calibration.received[0, 2:] == pytest.approx([3.0, 1.0])


@pytest.mark.parametrize(
    "x, y, zone",
    [
        (0.0, 0.0, 0), (0.5, 0.0, 1), (0.99, 0.01, 2),
        (0.1, 0.5, 3), (0.5, 0.5, 4), (0.9, 0.5, 5),
        (0.1, 0.9, 6), (0.5, 0.9, 7), (1.0, 1.0, 8),
        (-0.3, 1.5, 6),  # outside the screen -> clamped to the nearest zone
    ],
)
def test_point_to_zone(x, y, zone) -> None:
    assert point_to_zone(x, y, 3, 3) == zone

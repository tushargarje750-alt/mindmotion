"""Tests for face features with hand-crafted landmarks and rotation matrices."""

import numpy as np
import pytest

from src.config import load_config
from src.features.face_features import (
    BLENDSHAPE_NAMES,
    LEFT_EYE_EAR,
    RIGHT_EYE_EAR,
    extract_face_features,
    face_feature_names,
    head_pose_from_matrix,
)

WIDTH, HEIGHT = 1280, 720
SETTINGS = load_config()["face_features"]


def rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Build R = Rz(roll) @ Ry(yaw) @ Rx(pitch), the convention the code decodes."""
    yaw, pitch, roll = np.radians([yaw_deg, pitch_deg, roll_deg])
    rx = np.array([[1, 0, 0],
                   [0, np.cos(pitch), -np.sin(pitch)],
                   [0, np.sin(pitch), np.cos(pitch)]])
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)],
                   [0, 1, 0],
                   [-np.sin(yaw), 0, np.cos(yaw)]])
    rz = np.array([[np.cos(roll), -np.sin(roll), 0],
                   [np.sin(roll), np.cos(roll), 0],
                   [0, 0, 1]])
    return rz @ ry @ rx


def face_with_eyes(eye_height_px: float) -> np.ndarray:
    """A blank 478-point face where only the eye and mouth points are placed.

    Each eye is 30 px wide; ``eye_height_px`` is the lid opening.
    The mouth is 60 px wide and 12 px open.
    """
    pixels = np.zeros((478, 2))
    for indices, left_x in ((RIGHT_EYE_EAR, 500), (LEFT_EYE_EAR, 600)):
        p1, p2, p3, p4, p5, p6 = indices
        half = eye_height_px / 2
        pixels[p1] = (left_x, 300)
        pixels[p4] = (left_x + 30, 300)
        pixels[p2] = (left_x + 10, 300 - half)
        pixels[p3] = (left_x + 20, 300 - half)
        pixels[p5] = (left_x + 20, 300 + half)
        pixels[p6] = (left_x + 10, 300 + half)
    pixels[61] = (520, 400)
    pixels[291] = (580, 400)
    pixels[13] = (550, 394)
    pixels[14] = (550, 406)

    face = np.zeros((478, 3), dtype=np.float32)
    face[:, 0] = pixels[:, 0] / WIDTH
    face[:, 1] = pixels[:, 1] / HEIGHT
    return face


def extract(face, blendshapes=None, matrix=None):
    return extract_face_features(face, blendshapes or {}, matrix, WIDTH, HEIGHT, SETTINGS)


# ----------------------------------------------------------------------


def test_feature_names() -> None:
    names = face_feature_names()
    assert len(BLENDSHAPE_NAMES) == 51
    assert len(names) == 51 + 3 + 3 + 1
    assert len(names) == len(set(names))
    assert all(name.startswith("face_") for name in names)


def test_no_face_gives_zeros() -> None:
    result = extract(None)
    assert result["face_present"] == 0.0
    assert all(value == 0.0 for value in result.values())


@pytest.mark.parametrize("yaw, pitch, roll", [(0, 0, 0), (20, -10, 5), (-35, 15, -8)])
def test_head_pose_recovers_known_angles(yaw, pitch, roll) -> None:
    matrix = np.eye(4)
    matrix[:3, :3] = 2.0 * rotation_matrix(yaw, pitch, roll)  # x2 = face scale
    matrix[:3, 3] = [5, -3, -40]  # translation must not matter
    assert head_pose_from_matrix(matrix) == pytest.approx((yaw, pitch, roll), abs=1e-6)


def test_blendshapes_are_copied_and_missing_ones_are_zero() -> None:
    result = extract(face_with_eyes(10), {"browInnerUp": 0.8, "jawOpen": 0.3})
    assert result["face_bs_browInnerUp"] == pytest.approx(0.8)
    assert result["face_bs_jawOpen"] == pytest.approx(0.3)
    assert result["face_bs_mouthSmileLeft"] == 0.0
    assert result["face_present"] == 1.0


def test_eye_aspect_ratio_open_vs_closed() -> None:
    open_eyes = extract(face_with_eyes(10))
    closed_eyes = extract(face_with_eyes(1))
    # open: (10 + 10) / (2 * 30) = 0.333
    assert open_eyes["face_ear_left"] == pytest.approx(1 / 3, rel=1e-4)
    assert open_eyes["face_ear_right"] == pytest.approx(1 / 3, rel=1e-4)
    assert closed_eyes["face_ear_left"] < 0.05


def test_mouth_aspect_ratio() -> None:
    assert extract(face_with_eyes(10))["face_mar"] == pytest.approx(12 / 60, rel=1e-4)


def test_head_pose_written_into_features() -> None:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation_matrix(25, -5, 0)
    result = extract(face_with_eyes(10), matrix=matrix)
    assert result["face_yaw"] == pytest.approx(25)
    assert result["face_pitch"] == pytest.approx(-5)

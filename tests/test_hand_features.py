"""Tests for hand features, using a hand-crafted "fake hand".

The fake hand is drawn in pixel units (y grows downwards, like images),
with all fingers pointing straight up. The wrist-to-middle-knuckle bone is
exactly 100 pixels, so after normalization that bone has length 1.
"""

import numpy as np
import pytest

from src.config import load_config
from src.features.hand_features import (
    extract_hand_features,
    hand_feature_names,
    joint_angle_deg,
    normalize_hand,
)

WIDTH, HEIGHT = 1280, 720
SETTINGS = load_config()["hand_features"]

# (x, y) in pixels relative to the wrist; z = 0 for every point.
STRAIGHT_HAND_PIXELS = [
    (0, 0),                                            # 0 wrist
    (-30, -20), (-50, -45), (-65, -70), (-80, -95),    # thumb 1-4
    (-25, -90), (-25, -130), (-25, -160), (-25, -185), # index 5-8
    (0, -100), (0, -145), (0, -178), (0, -205),        # middle 9-12
    (25, -92), (25, -132), (25, -162), (25, -187),     # ring 13-16
    (45, -80), (45, -110), (45, -132), (45, -150),     # pinky 17-20
]
WRIST_POSITION = (0.5, 0.7)  # where the wrist sits in the image (normalized)


def make_hand(pixels=STRAIGHT_HAND_PIXELS, wrist=WRIST_POSITION, scale=1.0) -> np.ndarray:
    """Turn pixel offsets into MediaPipe-style normalized (21, 3) landmarks."""
    hand = np.zeros((21, 3), dtype=np.float32)
    for index, (x, y) in enumerate(pixels):
        hand[index, 0] = wrist[0] + scale * x / WIDTH
        hand[index, 1] = wrist[1] + scale * y / HEIGHT
    return hand


def with_points(changes: dict[int, tuple[int, int]]) -> list[tuple[int, int]]:
    pixels = list(STRAIGHT_HAND_PIXELS)
    for index, point in changes.items():
        pixels[index] = point
    return pixels


def features(hand, handedness="Right"):
    return extract_hand_features(hand, handedness, WIDTH, HEIGHT, SETTINGS)


# ----------------------------------------------------------------------


def test_feature_names_are_unique_and_prefixed() -> None:
    names = hand_feature_names()
    assert len(names) == len(set(names))
    assert all(name.startswith("hand_") for name in names)
    assert len(names) == 63 + 5 + 4 + 5 + 5 + 3 + 2 + 1


def test_no_hand_gives_zeros_and_absent_flag() -> None:
    result = features(None, None)
    assert set(result) == set(hand_feature_names())
    assert result["hand_present"] == 0.0
    assert all(value == 0.0 for value in result.values())


def test_normalization_puts_wrist_at_origin_with_unit_scale() -> None:
    points = normalize_hand(make_hand(), WIDTH, HEIGHT, "Right", True, 1e-6)
    assert points[0] == pytest.approx([0, 0, 0])
    assert np.linalg.norm(points[9]) == pytest.approx(1.0)


def test_shape_features_ignore_position_and_size() -> None:
    """Moving the hand or bringing it closer must not change shape features."""
    original = features(make_hand())
    moved_and_bigger = features(make_hand(wrist=(0.3, 0.8), scale=1.6))
    for name in hand_feature_names():
        if name.startswith("hand_index_tip"):
            continue  # raw image position is SUPPOSED to change
        assert moved_and_bigger[name] == pytest.approx(original[name], abs=1e-4), name


def test_aspect_ratio_is_corrected() -> None:
    """Index tip is 25 px left and 185 px up: distance = sqrt(25^2 + 185^2) / 100."""
    expected = np.hypot(25, 185) / 100
    assert features(make_hand())["hand_tipdist_index"] == pytest.approx(expected, rel=1e-4)


def test_straight_fingers_are_extended() -> None:
    result = features(make_hand())
    for finger in ["thumb", "index", "middle", "ring", "pinky"]:
        assert result[f"hand_angle_{finger}"] == pytest.approx(180, abs=1.0)
        assert result[f"hand_extended_{finger}"] == 1.0


def test_bent_index_finger_is_not_extended() -> None:
    bent = with_points({7: (-10, -110), 8: (-5, -95)})
    result = features(make_hand(bent))
    assert result["hand_angle_index"] < 90
    assert result["hand_extended_index"] == 0.0
    assert result["hand_extended_middle"] == 1.0


def test_pinch_distance_is_small_when_thumb_touches_index() -> None:
    pinching = with_points({4: (-25, -185)})  # thumb tip on the index tip
    result = features(make_hand(pinching))
    assert result["hand_pinch_index"] == pytest.approx(0.0, abs=1e-6)
    assert result["hand_pinch_middle"] > 0.2


def test_left_hand_is_mirrored_to_look_like_a_right_hand() -> None:
    """A left hand is the mirror image of a right hand -> identical features."""
    mirrored_pixels = [(-x, y) for x, y in STRAIGHT_HAND_PIXELS]
    right = features(make_hand(), "Right")
    left = features(make_hand(mirrored_pixels), "Left")
    for name in hand_feature_names():
        if name.startswith("hand_index_tip"):
            continue
        assert left[name] == pytest.approx(right[name], abs=1e-5), name


def test_palm_normal_is_a_unit_vector() -> None:
    result = features(make_hand())
    normal = [result[f"hand_palm_normal_{axis}"] for axis in "xyz"]
    assert np.linalg.norm(normal) == pytest.approx(1.0)
    # The fake hand is flat (z = 0), so the palm faces straight along z.
    assert abs(result["hand_palm_normal_z"]) == pytest.approx(1.0)


def test_index_tip_is_reported_from_the_users_point_of_view() -> None:
    hand = make_hand()
    result = features(hand)
    assert result["hand_index_tip_x"] == pytest.approx(1.0 - hand[8, 0])
    assert result["hand_index_tip_y"] == pytest.approx(hand[8, 1])


def test_degenerate_tiny_hand_is_treated_as_absent() -> None:
    result = features(make_hand(scale=0.0))
    assert result["hand_present"] == 0.0


def test_joint_angle_examples() -> None:
    origin = np.zeros(3)
    assert joint_angle_deg(np.array([1, 0, 0]), origin, np.array([-1, 0, 0])) == pytest.approx(180)
    assert joint_angle_deg(np.array([1, 0, 0]), origin, np.array([0, 1, 0])) == pytest.approx(90)

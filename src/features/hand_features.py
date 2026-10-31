"""Per-frame hand features.

From points to features
-----------------------
MediaPipe gives 21 (x, y, z) points per hand. We could feed those 63 raw
numbers straight into a classifier, but they mix together two things:

* **What we care about:** the *shape* of the hand (is it pinching? is the
  palm open? which fingers are extended?).
* **What we do NOT care about:** *where* the hand is in the image, *how big*
  it looks (distance from the camera), and *which* hand it is.

A classifier trained on raw coordinates would have to learn "a pinch on the
left of the image" and "a pinch on the right of the image" as separate
things. Good feature engineering removes these nuisance variations first
("normalization") and then measures shape directly (distances, angles).

Hand landmark numbering (MediaPipe)::

    0 wrist
    thumb : 1 CMC, 2 MCP, 3 IP,  4 tip
    index : 5 MCP, 6 PIP, 7 DIP, 8 tip
    middle: 9 MCP, 10 PIP, 11 DIP, 12 tip
    ring  : 13 MCP, 14 PIP, 15 DIP, 16 tip
    pinky : 17 MCP, 18 PIP, 19 DIP, 20 tip

(MCP = base knuckle, PIP = middle joint, DIP = joint near the tip,
IP = the thumb's single middle joint.)
"""

from __future__ import annotations

from typing import Any

import numpy as np

# ----------------------------------------------------------------------
# Landmark indices (fixed by MediaPipe's hand model, not tunable)
# ----------------------------------------------------------------------
WRIST = 0
MIDDLE_MCP = 9
INDEX_MCP = 5
PINKY_MCP = 17
THUMB_TIP = 4
INDEX_TIP = 8

FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
FINGERTIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}

# For each finger: (point before the joint, the joint, point after the joint).
# The bend angle is measured at the middle point.
BEND_JOINTS = {
    "thumb": (2, 3, 4),     # angle at the thumb IP joint
    "index": (5, 6, 7),     # angle at the index PIP joint
    "middle": (9, 10, 11),
    "ring": (13, 14, 15),
    "pinky": (17, 18, 19),
}

PINCH_FINGERS = ["index", "middle", "ring", "pinky"]  # thumb tip -> these tips


# ----------------------------------------------------------------------
# Feature names (fixed order, so every frame gives the same columns)
# ----------------------------------------------------------------------


def hand_feature_names() -> list[str]:
    """Return the names of all hand features, in a fixed order.

    Every name starts with ``hand_`` so experiments can select this
    modality just by the prefix.
    """
    names: list[str] = []
    for index in range(21):
        for axis in ("x", "y", "z"):
            names.append(f"hand_lm{index}_{axis}")
    names += [f"hand_tipdist_{finger}" for finger in FINGERS]
    names += [f"hand_pinch_{finger}" for finger in PINCH_FINGERS]
    names += [f"hand_angle_{finger}" for finger in FINGERS]
    names += [f"hand_extended_{finger}" for finger in FINGERS]
    names += ["hand_palm_normal_x", "hand_palm_normal_y", "hand_palm_normal_z"]
    names += ["hand_index_tip_x", "hand_index_tip_y"]
    names += ["hand_present"]
    return names


# ----------------------------------------------------------------------
# Step 1: normalization
# ----------------------------------------------------------------------


def to_pixel_units(hand: np.ndarray, image_width: int, image_height: int) -> np.ndarray:
    """Undo MediaPipe's per-axis scaling so distances and angles are correct.

    MediaPipe's x is divided by the image *width* and y by the image
    *height*. On a 1280x720 camera a step of 0.1 in x is 128 pixels but a
    step of 0.1 in y is only 72 pixels, so the coordinates are squashed.
    Angles and distances computed from squashed coordinates would be wrong.
    Multiplying back by the image size makes both axes use the same unit.
    MediaPipe's z uses roughly the same scale as x, so it is multiplied by
    the width.
    """
    points = hand.astype(np.float64).copy()
    points[:, 0] *= image_width
    points[:, 1] *= image_height
    points[:, 2] *= image_width
    return points


def normalize_hand(
    hand: np.ndarray,
    image_width: int,
    image_height: int,
    handedness: str | None,
    mirror_left_hand: bool,
    min_scale: float,
) -> np.ndarray | None:
    """Make the hand's coordinates independent of position, size and handedness.

    1. **Translate:** move the wrist to (0, 0, 0). Now the numbers no longer
       depend on *where* the hand is in the image.
    2. **Scale:** divide by the wrist-to-middle-knuckle distance (a bone
       length that barely changes with gestures). Now the numbers no longer
       depend on how close the hand is to the camera or how big it is.
    3. **Mirror left hands:** flip x for left hands, so a left-hand pinch
       produces the same numbers as a right-hand pinch.

    Returns:
        A (21, 3) array, or ``None`` if the hand is too small to measure.
    """
    points = to_pixel_units(hand, image_width, image_height)
    points = points - points[WRIST]

    scale = float(np.linalg.norm(points[MIDDLE_MCP]))
    if scale < min_scale:
        return None
    points = points / scale

    if mirror_left_hand and handedness == "Left":
        points[:, 0] = -points[:, 0]
    return points


# ----------------------------------------------------------------------
# Step 2: shape measurements on the normalized hand
# ----------------------------------------------------------------------


def joint_angle_deg(before: np.ndarray, joint: np.ndarray, after: np.ndarray) -> float:
    """Angle at ``joint`` between the two bones, in degrees.

    180 degrees = the finger is perfectly straight at this joint;
    smaller angles = more bent. Computed with the dot-product formula
    ``cos(angle) = (a . b) / (|a| |b|)``.
    """
    bone_a = before - joint
    bone_b = after - joint
    length_product = np.linalg.norm(bone_a) * np.linalg.norm(bone_b)
    if length_product == 0:
        return 0.0
    cosine = float(np.dot(bone_a, bone_b) / length_product)
    cosine = max(-1.0, min(1.0, cosine))  # protect against tiny rounding errors
    return float(np.degrees(np.arccos(cosine)))


def palm_normal(points: np.ndarray) -> np.ndarray:
    """Unit vector sticking out of the palm (which way the palm faces).

    Two vectors lying in the palm (wrist -> index knuckle and
    wrist -> pinky knuckle) are combined with the *cross product*, which
    gives a vector perpendicular to both. Its z-part tells whether the palm
    faces the camera or faces away, which separates "open palm = cancel"
    from the back of the hand.
    """
    to_index = points[INDEX_MCP] - points[WRIST]
    to_pinky = points[PINKY_MCP] - points[WRIST]
    normal = np.cross(to_index, to_pinky)
    length = np.linalg.norm(normal)
    if length == 0:
        return np.zeros(3)
    return normal / length


def finger_angles(points: np.ndarray) -> dict[str, float]:
    """Bend angle of each finger at its middle joint."""
    return {
        finger: joint_angle_deg(points[a], points[b], points[c])
        for finger, (a, b, c) in BEND_JOINTS.items()
    }


def extended_flags(
    angles: dict[str, float], finger_threshold: float, thumb_threshold: float
) -> dict[str, float]:
    """1.0 if a finger is (nearly) straight, else 0.0."""
    flags = {}
    for finger, angle in angles.items():
        threshold = thumb_threshold if finger == "thumb" else finger_threshold
        flags[finger] = 1.0 if angle > threshold else 0.0
    return flags


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------


def empty_hand_features() -> dict[str, float]:
    """All hand features set to 0 with ``hand_present = 0`` (no hand detected).

    Classifiers need a value in every column on every frame. Zeros plus the
    ``hand_present`` flag let the classifier learn "no hand here" instead of
    crashing on missing values.
    """
    return {name: 0.0 for name in hand_feature_names()}


def extract_hand_features(
    hand: np.ndarray | None,
    handedness: str | None,
    image_width: int,
    image_height: int,
    settings: dict[str, Any],
) -> dict[str, float]:
    """Compute all per-frame hand features.

    Args:
        hand: (21, 3) landmarks from MediaPipe (un-mirrored image), or ``None``.
        handedness: ``"Left"``, ``"Right"`` or ``None``.
        image_width: Frame width in pixels.
        image_height: Frame height in pixels.
        settings: The ``hand_features`` section of config.yaml.

    Returns:
        A dict with every name from :func:`hand_feature_names`.
    """
    features = empty_hand_features()
    if hand is None:
        return features

    points = normalize_hand(
        hand,
        image_width,
        image_height,
        handedness,
        settings["mirror_left_hand"],
        settings["min_hand_scale"],
    )
    if points is None:
        return features

    # 63 normalized coordinates
    for index in range(21):
        for axis_number, axis in enumerate(("x", "y", "z")):
            features[f"hand_lm{index}_{axis}"] = float(points[index, axis_number])

    # Fingertip distance from the wrist (wrist is the origin after normalization)
    for finger, tip in FINGERTIPS.items():
        features[f"hand_tipdist_{finger}"] = float(np.linalg.norm(points[tip]))

    # Pinch distances: thumb tip to each other fingertip
    for finger in PINCH_FINGERS:
        distance = np.linalg.norm(points[THUMB_TIP] - points[FINGERTIPS[finger]])
        features[f"hand_pinch_{finger}"] = float(distance)

    # Bend angles and extended flags
    angles = finger_angles(points)
    flags = extended_flags(
        angles, settings["extended_angle_deg"], settings["thumb_extended_angle_deg"]
    )
    for finger in FINGERS:
        features[f"hand_angle_{finger}"] = angles[finger]
        features[f"hand_extended_{finger}"] = flags[finger]

    # Which way the palm faces
    normal = palm_normal(points)
    features["hand_palm_normal_x"] = float(normal[0])
    features["hand_palm_normal_y"] = float(normal[1])
    features["hand_palm_normal_z"] = float(normal[2])

    # Raw index fingertip position in image space (0..1).
    # NOT normalized on purpose: later we need its movement across the screen.
    # The camera faces the user, so moving the finger to the user's right
    # moves it LEFT in the camera image. "1 - x" turns this around: a larger
    # value always means further towards the user's right (screen right).
    features["hand_index_tip_x"] = 1.0 - float(hand[INDEX_TIP, 0])
    features["hand_index_tip_y"] = float(hand[INDEX_TIP, 1])

    features["hand_present"] = 1.0
    return features

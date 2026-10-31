"""Combine hand, face and gaze features into ONE feature row per video frame.

This is the bridge between the landmark detector and everything that
follows: recording (Phase 4) stores raw landmarks, and this function turns
any recorded or live frame into a flat ``{feature_name: value}`` dict.
In Phase 3, sequences of these rows are grouped into time windows.

Every column name starts with ``hand_``, ``face_`` or ``gaze_``, so an
experiment can keep only one modality by filtering column names, e.g.
``[c for c in columns if c.startswith("hand_")]``.
"""

from __future__ import annotations

from typing import Any

from src.capture.landmarker import FrameLandmarks
from src.features.face_features import extract_face_features, face_feature_names
from src.features.gaze_features import (
    CalibrationModel,
    extract_gaze_features,
    gaze_feature_names,
)
from src.features.hand_features import extract_hand_features, hand_feature_names

MODALITY_PREFIXES = ("hand_", "face_", "gaze_")


def frame_feature_names() -> list[str]:
    """All per-frame feature names: hand, then face, then gaze."""
    return hand_feature_names() + face_feature_names() + gaze_feature_names()


def extract_frame_features(
    frame: FrameLandmarks,
    config: dict[str, Any],
    calibration: CalibrationModel | None = None,
) -> dict[str, float]:
    """Compute every per-frame feature for one :class:`FrameLandmarks`.

    Args:
        frame: Landmarks detected in one video frame.
        config: The full config dictionary (from ``load_config()``).
        calibration: Optional gaze calibration for this participant.

    Returns:
        A dict containing exactly the names from :func:`frame_feature_names`.
    """
    width, height = frame.image_width, frame.image_height

    hand = extract_hand_features(
        frame.hand, frame.handedness, width, height, config["hand_features"]
    )
    face = extract_face_features(
        frame.face, frame.blendshapes, frame.face_matrix, width, height,
        config["face_features"],
    )
    # Gaze re-uses the head pose that the face features already computed.
    gaze = extract_gaze_features(
        frame.face,
        frame.blendshapes,
        face["face_yaw"],
        face["face_pitch"],
        width,
        height,
        config["gaze_features"],
        config["gaze_grid"],
        calibration,
    )
    return {**hand, **face, **gaze}

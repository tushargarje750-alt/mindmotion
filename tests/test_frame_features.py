"""Tests for combining all modalities into one feature row."""

import numpy as np

from src.capture.landmarker import FrameLandmarks
from src.config import load_config
from src.features.frame_features import (
    MODALITY_PREFIXES,
    extract_frame_features,
    frame_feature_names,
)

CONFIG = load_config()


def test_every_name_has_a_modality_prefix_and_is_unique() -> None:
    names = frame_feature_names()
    assert len(names) == len(set(names))
    assert all(name.startswith(MODALITY_PREFIXES) for name in names)


def test_empty_frame_has_all_columns_and_all_flags_off() -> None:
    frame = FrameLandmarks(timestamp_ms=0, image_width=1280, image_height=720)
    row = extract_frame_features(frame, CONFIG)
    assert list(row) == frame_feature_names()
    assert row["hand_present"] == 0.0
    assert row["face_present"] == 0.0
    assert row["gaze_valid"] == 0.0


def test_face_only_frame() -> None:
    rng = np.random.default_rng(0)
    face = rng.uniform(0.3, 0.7, size=(478, 3)).astype(np.float32)
    frame = FrameLandmarks(
        timestamp_ms=0, image_width=1280, image_height=720,
        face=face, blendshapes={"browInnerUp": 0.5}, face_matrix=np.eye(4),
    )
    row = extract_frame_features(frame, CONFIG)
    assert row["hand_present"] == 0.0
    assert row["face_present"] == 1.0
    assert row["face_bs_browInnerUp"] == 0.5
    assert all(np.isfinite(value) for value in row.values())

"""Saving and loading raw recordings must not change any landmark."""

import numpy as np
import pytest

from src.capture.landmarker import FrameLandmarks
from src.dataset.raw_format import (
    META_COLUMNS,
    frame_to_raw_columns,
    load_session,
    raw_row_to_frame,
    save_session,
)


def meta(index: int) -> dict:
    return {
        "meta_participant": "P01", "meta_session": "S1", "meta_session_type": "trials",
        "meta_trial": 0, "meta_step": -1, "meta_task": "", "meta_frame": index,
        "meta_timestamp_ms": 33 * index, "meta_phase": "active", "meta_intent": "move",
        "meta_target_zone": 3, "meta_glasses": False, "meta_image_width": 640,
        "meta_image_height": 480, "meta_synthetic": False,
    }


def full_frame() -> FrameLandmarks:
    rng = np.random.default_rng(1)
    return FrameLandmarks(
        timestamp_ms=0, image_width=640, image_height=480,
        hand=rng.random((21, 3)).astype(np.float32), handedness="Left",
        face=rng.random((478, 3)).astype(np.float32),
        blendshapes={"browInnerUp": 0.25, "jawOpen": 0.5},
        face_matrix=np.eye(4, dtype=np.float32),
    )


def test_meta_columns_are_documented() -> None:
    assert all(name.startswith("meta_") for name in META_COLUMNS)


def test_round_trip_through_parquet(tmp_path) -> None:
    original = full_frame()
    empty = FrameLandmarks(timestamp_ms=0, image_width=640, image_height=480)
    rows = [
        {**meta(0), **frame_to_raw_columns(original)},
        {**meta(1), **frame_to_raw_columns(empty)},
    ]
    path = save_session(rows, tmp_path / "session.parquet")
    table = load_session(path)
    assert len(table) == 2

    restored = raw_row_to_frame(table.iloc[0].to_dict())
    np.testing.assert_allclose(restored.hand, original.hand)
    np.testing.assert_allclose(restored.face, original.face)
    np.testing.assert_allclose(restored.face_matrix, original.face_matrix)
    assert restored.handedness == "Left"
    assert restored.blendshapes["browInnerUp"] == pytest.approx(0.25)
    assert restored.blendshapes["mouthSmileLeft"] == 0.0
    assert restored.timestamp_ms == 0 and restored.image_width == 640

    nothing = raw_row_to_frame(table.iloc[1].to_dict())
    assert nothing.hand is None and nothing.face is None and nothing.handedness is None
    assert nothing.blendshapes == {}


def test_session_with_no_detections_at_all_can_be_saved(tmp_path) -> None:
    empty = FrameLandmarks(timestamp_ms=0, image_width=640, image_height=480)
    rows = [{**meta(i), **frame_to_raw_columns(empty)} for i in range(3)]
    table = load_session(save_session(rows, tmp_path / "empty.parquet"))
    assert raw_row_to_frame(table.iloc[0].to_dict()).hand is None


def test_missing_metadata_is_rejected(tmp_path) -> None:
    row = frame_to_raw_columns(full_frame())
    with pytest.raises(ValueError, match="missing metadata"):
        save_session([row], tmp_path / "bad.parquet")

"""Tests for the MediaPipe-result conversion helpers.

We cannot use a webcam or the real models in tests, so we build tiny fake
"result" objects that look like MediaPipe's (same attribute names) and
check that the conversion to NumPy arrays is correct.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from src.capture.landmarker import (
    FrameLandmarks,
    MultimodalLandmarker,
    landmarks_to_array,
    parse_face_result,
    parse_hand_result,
)
from src.capture.webcam_test import update_fps


def fake_points(count: int) -> list[SimpleNamespace]:
    """Make `count` fake landmarks with predictable coordinates."""
    return [SimpleNamespace(x=i / 100, y=i / 200, z=-i / 1000) for i in range(count)]


def fake_category(name: str, score: float) -> SimpleNamespace:
    return SimpleNamespace(category_name=name, score=score)


def test_landmarks_to_array_shape_and_values() -> None:
    array = landmarks_to_array(fake_points(21))
    assert array.shape == (21, 3)
    assert array[5] == pytest.approx([0.05, 0.025, -0.005])


def test_parse_hand_result_with_hand() -> None:
    result = SimpleNamespace(
        hand_landmarks=[fake_points(21)],
        handedness=[[fake_category("Right", 0.98)]],
    )
    hand, handedness = parse_hand_result(result)
    assert hand.shape == (21, 3)
    assert handedness == "Right"


def test_parse_hand_result_without_hand() -> None:
    result = SimpleNamespace(hand_landmarks=[], handedness=[])
    assert parse_hand_result(result) == (None, None)


def test_parse_face_result_with_face() -> None:
    matrix = np.eye(4)
    result = SimpleNamespace(
        face_landmarks=[fake_points(478)],
        face_blendshapes=[[
            fake_category("_neutral", 0.1),
            fake_category("browInnerUp", 0.7),
            fake_category("eyeBlinkLeft", 0.2),
        ]],
        facial_transformation_matrixes=[matrix],
    )
    face, blendshapes, face_matrix = parse_face_result(result)
    assert face.shape == (478, 3)
    assert blendshapes == pytest.approx({"browInnerUp": 0.7, "eyeBlinkLeft": 0.2})
    assert "_neutral" not in blendshapes
    assert face_matrix.shape == (4, 4)


def test_parse_face_result_without_face() -> None:
    result = SimpleNamespace(
        face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[]
    )
    face, blendshapes, face_matrix = parse_face_result(result)
    assert face is None and blendshapes == {} and face_matrix is None


def test_frame_presence_flags() -> None:
    empty = FrameLandmarks(timestamp_ms=0, image_width=640, image_height=480)
    assert not empty.hand_present and not empty.face_present

    full = FrameLandmarks(
        timestamp_ms=0, image_width=640, image_height=480,
        hand=np.zeros((21, 3)), face=np.zeros((478, 3)),
    )
    assert full.hand_present and full.face_present


def test_missing_model_file_gives_helpful_error(tmp_path) -> None:
    settings = {"hand": {}, "face": {}}
    with pytest.raises(FileNotFoundError, match="download_models"):
        MultimodalLandmarker(tmp_path / "missing.task", None, settings)


def test_timestamps_always_increase() -> None:
    landmarker = MultimodalLandmarker(None, None, {})
    first = landmarker._next_timestamp(100)
    second = landmarker._next_timestamp(100)  # same time again
    third = landmarker._next_timestamp(50)    # time going backwards
    assert first < second < third


def test_process_with_no_detectors_returns_empty_frame() -> None:
    landmarker = MultimodalLandmarker(None, None, {})
    frame = landmarker.process(np.zeros((48, 64, 3), dtype=np.uint8), 0)
    assert frame.image_width == 64 and frame.image_height == 48
    assert not frame.hand_present and not frame.face_present


def test_fps_smoothing() -> None:
    assert update_fps(0.0, 0.05, 0.9) == pytest.approx(20.0)        # first value
    assert update_fps(20.0, 0.025, 0.9) == pytest.approx(22.0)      # 0.9*20 + 0.1*40


def test_handedness_label_can_be_swapped() -> None:
    result = SimpleNamespace(
        hand_landmarks=[fake_points(21)],
        handedness=[[fake_category("Right", 0.98)]],
    )
    assert parse_hand_result(result, swap_label=True)[1] == "Left"
    assert parse_hand_result(result, swap_label=False)[1] == "Right"


def test_mirrored_drawing_flips_x() -> None:
    from src.capture.drawing import to_pixels

    points = np.array([[0.25, 0.5, 0.0]])
    assert to_pixels(points, 100, 100, mirror=False)[0].tolist() == [25, 50]
    assert to_pixels(points, 100, 100, mirror=True)[0].tolist() == [75, 50]


def test_feature_panel_formats_every_line() -> None:
    from src.capture.webcam_test import FEATURE_PANEL, feature_panel_lines

    row = {name: 0.5 for _, name, _ in FEATURE_PANEL}
    lines = feature_panel_lines(row)
    assert lines[0].startswith("pinch thumb-index")
    assert any(" / " in line for line in lines)  # paired values share one line

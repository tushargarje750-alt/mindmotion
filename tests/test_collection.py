"""Tests for Phase 4: planning, recording buffer, and the real app loops.

The app loops run in *headless* mode: no window is shown, key presses are
scripted, and a simulated participant (from the synthetic generator)
looks at whatever target the app is currently displaying. So calibration,
recording, pause/redo/quit and saving are all tested without a webcam.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.calibration.gaze_calibration import evaluate_calibration, run_calibration
from src.calibration.gaze_mapping import fit_gaze_mapping, save_calibration
from src.capture.landmarker import FrameLandmarks
from src.collection.planning import phase_at, plan_sequences, plan_trials, zone_center
from src.collection.prompted_recorder import record_trials
from src.collection.recording import RecordingBuffer, is_valid_participant_id, next_session_id
from src.collection.screen import KEY_SPACE, CollectionScreen
from src.collection.sequence_tasks import record_sequences
from src.config import load_config
from src.dataset.build_dataset import build
from src.dataset.raw_format import load_session
from src.dataset.synthetic import (
    head_and_eyes,
    make_participant,
    render_face,
    render_hand,
    rotation_matrix,
)

CONFIG = load_config()
# A small "screen" keeps the tests fast; positions are fractions, so nothing else changes.
CONFIG["screen"] = {"width": 320, "height": 200}
CONFIG["collection"] = {**CONFIG["collection"], "target_radius_px": 15, "show_preview": False}
FRAME_MS = 33
# Frames in one prompted trial (ready + active + rest), computed from the config.
TRIAL_FRAMES = round(sum(CONFIG["collection"][k] for k in ("ready_seconds", "active_seconds", "rest_seconds"))
                     * 1000 / FRAME_MS)


# ----------------------------------------------------------------------
# Fake camera and simulated participant
# ----------------------------------------------------------------------


class FakeCamera:
    """Returns a tiny black image and a clock that advances one frame per read."""

    def __init__(self) -> None:
        self.time_ms = 0

    def read(self):
        self.time_ms += FRAME_MS
        return np.zeros((4, 4, 3), dtype=np.uint8), self.time_ms

    def close(self) -> None:
        pass


class SimulatedParticipant:
    """Pretends to be MediaPipe watching a fake person who looks at the screen's target."""

    def __init__(self, seed: int = 3) -> None:
        self.person = make_participant(0, CONFIG["synthetic"], seed)
        self.width = CONFIG["synthetic"]["image_width"]
        self.height = CONFIG["synthetic"]["image_height"]
        self.screen: CollectionScreen | None = None

    def process(self, image, timestamp_ms: int) -> FrameLandmarks:
        target = self.screen.current_target or (0.5, 0.5)
        yaw, pitch, roll, eye_h, eye_v = head_and_eyes(self.person, np.array(target), np.zeros(3))
        frame = FrameLandmarks(timestamp_ms=timestamp_ms, image_width=self.width, image_height=self.height)
        frame.face = render_face(self.person, eye_h, eye_v, False, 0.0, self.width, self.height)
        frame.face_matrix = rotation_matrix(yaw, pitch, roll)
        frame.blendshapes = {}
        frame.hand = render_hand(self.person, "point", 0.0, 120.0, self.person.rest_wrist, self.width, self.height)
        frame.handedness = self.person.handedness
        return frame


def headless_screen(keys: dict[int, int] | None = None) -> CollectionScreen:
    participant = SimulatedParticipant()
    screen = CollectionScreen(CONFIG, FakeCamera(), participant, "test", headless=True, scripted_keys=keys)
    participant.screen = screen
    return screen


def short_config(**collection_overrides) -> dict:
    """A copy of the config with shorter trials so tests run quickly."""
    config = {**CONFIG, "collection": {**CONFIG["collection"], **collection_overrides}}
    return config


# ----------------------------------------------------------------------
# Planning
# ----------------------------------------------------------------------


def test_plan_trials_is_balanced_shuffled_and_reproducible() -> None:
    trials = plan_trials(CONFIG["intents"], 3, np.random.default_rng(0))
    counts = pd.Series([t.intent for t in trials]).value_counts()
    assert (counts == 3).all() and len(counts) == 8
    assert [t.index for t in trials] == list(range(24))
    assert all(t.target_zone == -1 for t in trials if t.intent == "idle")
    assert all(0 <= t.target_zone <= 8 for t in trials if t.intent != "idle")
    again = plan_trials(CONFIG["intents"], 3, np.random.default_rng(0))
    assert trials == again                                  # same seed -> same plan
    assert [t.intent for t in trials] != sorted(t.intent for t in trials)  # actually shuffled


def test_sequence_clicks_use_the_target_of_the_move_before() -> None:
    tasks = {"t": ["move", "left_click", "drag", "idle"]}
    sequence = plan_sequences(tasks, 1, np.random.default_rng(1))[0]
    move, click, drag, idle = sequence.steps
    assert click.target_zone == move.target_zone
    assert drag.target_zone == move.target_zone
    assert idle.target_zone == -1


def test_phase_at() -> None:
    phases = [("ready", 1.5), ("active", 3.0), ("rest", 1.0)]
    assert phase_at(0.0, phases)[:2] == (0, "ready")
    assert phase_at(1.5, phases)[:2] == (1, "active")
    index, name, left = phase_at(4.0, phases)
    assert (index, name) == (1, "active") and left == pytest.approx(0.5)
    assert phase_at(5.5, phases)[1] is None


def test_zone_center() -> None:
    assert zone_center(0, 3, 3) == pytest.approx((1 / 6, 1 / 6))
    assert zone_center(4, 3, 3) == pytest.approx((0.5, 0.5))
    assert zone_center(8, 3, 3) == pytest.approx((5 / 6, 5 / 6))


# ----------------------------------------------------------------------
# Recording buffer
# ----------------------------------------------------------------------


def test_buffer_drop_and_renumber(tmp_path: Path) -> None:
    buffer = RecordingBuffer("P01", "S1", "trials", glasses=False)
    for trial in range(3):
        for i in range(4):
            frame = FrameLandmarks(timestamp_ms=100 * trial + i, image_width=64, image_height=48)
            buffer.add(frame, trial, "active", "move", 4)
    assert buffer.drop_trial(1) == 4
    assert buffer.completed_trials() == [0, 2]
    assert [row["meta_frame"] for row in buffer.rows()] == list(range(8))

    path = buffer.save(tmp_path)
    assert path.name.startswith("P01_S1_") and path.suffix == ".parquet"
    assert next_session_id(tmp_path, "P01") == "S2"
    assert next_session_id(tmp_path, "P02") == "S1"


def test_participant_ids() -> None:
    assert is_valid_participant_id("P01")
    assert not is_valid_participant_id("")
    assert not is_valid_participant_id("P 01")
    assert not is_valid_participant_id("../hack")


# ----------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------


def test_evaluate_calibration_on_a_perfect_model() -> None:
    zones = np.repeat(np.arange(9), 5)
    targets = np.array([zone_center(z, 3, 3) for z in zones])
    inputs = np.column_stack([targets, np.zeros((len(zones), 2))])
    model = fit_gaze_mapping(inputs, targets, {**CONFIG["calibration"], "ridge_alpha": 1e-6})
    report = evaluate_calibration(model, inputs, zones, CONFIG["gaze_grid"])
    assert report["zone_accuracy"] == 1.0
    assert report["mean_error"] < 0.01
    assert all(value == 1.0 for value in report["per_zone_accuracy"].values())


def test_calibration_app_with_simulated_participant() -> None:
    screen = headless_screen()
    result = run_calibration(screen, CONFIG, np.random.default_rng(0))
    assert result is not None
    _, report = result
    assert report["zone_accuracy"] > 0.9
    assert report["mean_error"] < 0.1
    assert report["weak_zones"] == []


def test_calibration_can_be_quit() -> None:
    screen = headless_screen(keys={30: ord("q")})   # Q while the dots are showing
    assert run_calibration(screen, CONFIG, np.random.default_rng(0)) is None


# ----------------------------------------------------------------------
# Prompted recorder and sequence tasks
# ----------------------------------------------------------------------


def trial_blocks(table: pd.DataFrame) -> list[int]:
    """Order in which trials appear in the saved file (each trial once if no duplicates)."""
    order = table["meta_trial"].tolist()
    return [trial for i, trial in enumerate(order) if i == 0 or trial != order[i - 1]]


def test_recorder_saves_every_trial_with_its_phases(tmp_path: Path) -> None:
    screen = headless_screen()
    buffer = RecordingBuffer("P01", "S1", "trials", glasses=False)
    assert record_trials(screen, CONFIG, buffer, reps=1, rng=np.random.default_rng(0))
    table = load_session(buffer.save(tmp_path))

    assert sorted(table["meta_trial"].unique()) == list(range(8))
    assert set(table["meta_intent"]) == set(CONFIG["intents"])
    per_trial = table.groupby("meta_trial")["meta_phase"].value_counts().unstack()
    collection = CONFIG["collection"]
    expected_active = collection["active_seconds"] * 1000 / FRAME_MS
    assert per_trial["active"].between(expected_active - 2, expected_active + 2).all()
    assert (table["meta_frame"].to_numpy() == np.arange(len(table))).all()
    assert len(trial_blocks(table)) == 8


def test_redo_rerecords_the_previous_trial(tmp_path: Path) -> None:
    # Press R early in the 4th trial (plus 1 intro frame).
    screen = headless_screen(keys={1 + 3 * TRIAL_FRAMES + 20: ord("r")})
    buffer = RecordingBuffer("P01", "S1", "trials", glasses=False)
    assert record_trials(screen, CONFIG, buffer, reps=1, rng=np.random.default_rng(0))
    table = load_session(buffer.save(tmp_path))
    assert trial_blocks(table) == list(range(8))  # trial 3 redone; no trial stored twice


def test_pause_restarts_the_current_trial(tmp_path: Path) -> None:
    screen = headless_screen(keys={1 + TRIAL_FRAMES + 50: KEY_SPACE})
    buffer = RecordingBuffer("P01", "S1", "trials", glasses=False)
    assert record_trials(screen, CONFIG, buffer, reps=1, rng=np.random.default_rng(0))
    table = load_session(buffer.save(tmp_path))
    assert trial_blocks(table) == list(range(8))


def test_quit_keeps_only_completed_trials(tmp_path: Path) -> None:
    screen = headless_screen(keys={1 + 2 * TRIAL_FRAMES + 30: ord("q")})
    buffer = RecordingBuffer("P01", "S1", "trials", glasses=False)
    assert not record_trials(screen, CONFIG, buffer, reps=1, rng=np.random.default_rng(0))
    assert buffer.completed_trials() == [0, 1]


def test_sequence_tasks_label_each_step(tmp_path: Path) -> None:
    tasks = {"click_and_rest": ["move", "left_click", "idle"]}
    config = {**short_config(sequence_step_seconds=1.0), "sequence_tasks": tasks}
    screen = headless_screen()
    buffer = RecordingBuffer("P01", "S2", "sequence", glasses=True)
    assert record_sequences(screen, config, buffer, reps=2, rng=np.random.default_rng(0))
    table = load_session(buffer.save(tmp_path))

    active = table[table["meta_phase"] == "active"]
    for _, trial in active.groupby("meta_trial"):
        steps = trial.drop_duplicates("meta_step")
        assert steps["meta_step"].tolist() == [0, 1, 2]
        assert steps["meta_intent"].tolist() == ["move", "left_click", "idle"]
    assert (table["meta_session_type"] == "sequence").all()
    assert table["meta_glasses"].all()


def test_recorded_session_builds_into_labeled_windows(tmp_path: Path) -> None:
    """Recorder output -> build_dataset: the real data path, end to end."""
    raw_dir, calibration_dir, out_dir = tmp_path / "raw", tmp_path / "cal", tmp_path / "out"
    screen = headless_screen()
    result = run_calibration(screen, CONFIG, np.random.default_rng(0))
    save_calibration(result[0], calibration_dir / "P01.joblib")

    buffer = RecordingBuffer("P01", "S1", "trials", glasses=False)
    record_trials(screen, CONFIG, buffer, reps=1, rng=np.random.default_rng(0))
    buffer.save(raw_dir)

    _, windows = build(raw_dir, calibration_dir, out_dir, CONFIG)
    assert set(windows["meta_intent"]) == set(CONFIG["intents"])
    fixating = windows[windows["meta_intent"] != "idle"]
    # The simulated participant always looks at the target -> calibrated zone matches.
    assert (fixating["gaze_zone_mode"] == fixating["meta_target_zone"]).mean() > 0.9


def test_preview_draws_camera_view_and_status() -> None:
    config = {**CONFIG, "collection": {**CONFIG["collection"], "show_preview": True, "preview_width_px": 80}}
    participant = SimulatedParticipant()
    camera = FakeCamera()
    camera.read = lambda: (np.full((90, 160, 3), 100, dtype=np.uint8), 33)
    screen = CollectionScreen(config, camera, participant, "test", headless=True)
    participant.screen = screen
    screen.capture()
    canvas = screen.blank()
    before = canvas.copy()
    screen.preview(canvas)
    assert (canvas != before).any()


def test_frame_rate_report_warns_about_slow_trials() -> None:
    from src.collection.recording import active_frame_rates, frame_rate_report

    def rows(trial: int, fps: float) -> list[dict]:
        return [{"meta_phase": "active", "meta_trial": trial, "meta_step": -1,
                 "meta_timestamp_ms": int(i * 1000 / fps)} for i in range(int(3 * fps))]

    data = rows(0, 30) + rows(1, 10)
    rates = sorted(active_frame_rates(data))
    assert rates[0] == pytest.approx(10, rel=0.05) and rates[1] == pytest.approx(30, rel=0.05)
    assert "Warning" in frame_rate_report(data, minimum_ok_fps=12)
    assert "Warning" not in frame_rate_report(rows(0, 30), minimum_ok_fps=12)


def test_recorder_can_limit_the_session_to_some_intents(tmp_path: Path) -> None:
    screen = headless_screen()
    buffer = RecordingBuffer("P01", "S3", "trials", glasses=False)
    chosen = ["left_click", "right_click", "drag"]
    assert record_trials(screen, CONFIG, buffer, reps=2, rng=np.random.default_rng(0), intents=chosen)
    table = load_session(buffer.save(tmp_path))
    assert set(table["meta_intent"]) == set(chosen)
    assert table.groupby("meta_intent")["meta_trial"].nunique().tolist() == [2, 2, 2]

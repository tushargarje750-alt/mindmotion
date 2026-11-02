"""Tests for Phase 8: live window, smoothing, next action, pointer control, demo app (via replay)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.demo.live import (
    ActionHistory,
    IntentSmoother,
    LiveState,
    LiveWindow,
    PointerController,
    next_action_probabilities,
)
from src.demo.overlay import OverlayInfo, render
from src.features.frame_features import frame_feature_names
from src.features.window_features import compute_window_features
from src.sequence.markov import START, MarkovPredictor

CONFIG = load_config()
CONTROL = CONFIG["demo"]["control"]


def frame_row(value: float = 0.0) -> dict[str, float]:
    row = {name: value for name in frame_feature_names()}
    row.update({"hand_present": 1.0, "face_present": 1.0, "gaze_valid": 1.0})
    return row


# ----------------------------------------------------------------------
# Rolling window
# ----------------------------------------------------------------------


def test_live_window_keeps_only_the_last_second() -> None:
    window = LiveWindow(1.0, min_frames=10)
    for i in range(90):                                  # 3 s at 30 fps
        window.add(i * 1000 / 30, frame_row())
    assert len(window.rows) == 30
    assert window.ready()
    times = [row["meta_timestamp_ms"] for row in window.rows]
    assert times[-1] - times[0] < 1000


def test_live_window_features_match_training_features() -> None:
    window = LiveWindow(1.0, min_frames=10)
    rows = []
    for i in range(30):
        row = frame_row()
        row["hand_pinch_index"] = 0.1 * (i % 5)
        window.add(i * 33.0, row)
        rows.append({**row, "meta_timestamp_ms": i * 33.0})
    expected = compute_window_features(pd.DataFrame(rows), CONFIG["windows"])
    assert window.features(CONFIG["windows"]) == pytest.approx(expected)


# ----------------------------------------------------------------------
# Smoothing and history
# ----------------------------------------------------------------------


def test_smoother_ignores_a_single_odd_prediction() -> None:
    smoother = IntentSmoother(votes=5, threshold=0.5)
    for _ in range(5):
        smoother.add("move", 0.9)
    shown, _ = smoother.add("left_click", 0.95)          # one flicker
    assert shown == "move"


def test_smoother_switches_after_a_majority() -> None:
    smoother = IntentSmoother(votes=5, threshold=0.5)
    for _ in range(5):
        smoother.add("move", 0.9)
    for _ in range(3):
        shown, confidence = smoother.add("cancel", 0.8)
    assert shown == "cancel" and confidence == pytest.approx(0.8)


def test_smoother_needs_enough_confidence() -> None:
    smoother = IntentSmoother(votes=3, threshold=0.6)
    for _ in range(3):
        shown, _ = smoother.add("drag", 0.4)             # majority, but unsure
    assert shown is None


def test_action_history_records_changes_only() -> None:
    history = ActionHistory()
    assert history.push("move")
    assert not history.push("move")
    assert not history.push(None)
    assert history.push("left_click")
    assert (history.previous, history.current) == ("move", "left_click")


def test_next_action_excludes_the_current_action() -> None:
    states = ["move", "left_click", "idle"]
    markov = MarkovPredictor(states, 2, 1.0).fit([START, "move"], ["move", "left_click"], ["left_click", "idle"])
    bundle = {"markov": markov, "next_classifier": None, "states": states}
    history = ActionHistory()
    assert next_action_probabilities({"markov": None}, history, None, 0.8) is None
    history.push("move")
    p = next_action_probabilities(bundle, history, None, 0.8)
    assert p[states.index("move")] == 0.0
    assert p.sum() == pytest.approx(1.0)
    assert states[int(p.argmax())] == "left_click"


# ----------------------------------------------------------------------
# Pointer control (fake mouse)
# ----------------------------------------------------------------------


class FakeMouse:
    def __init__(self) -> None:
        self.FAILSAFE = False
        self.log: list[tuple] = []

    def size(self):
        return (1000, 500)

    def moveTo(self, x, y):  # noqa: N802
        self.log.append(("move", x, y))

    def click(self, button="left"):
        self.log.append(("click", button))

    def scroll(self, clicks):
        self.log.append(("scroll", clicks))

    def mouseDown(self):  # noqa: N802
        self.log.append(("down",))

    def mouseUp(self):  # noqa: N802
        self.log.append(("up",))

    def kinds(self) -> list[str]:
        return [entry[0] for entry in self.log if entry[0] != "move"]


def run_intent(controller, intent, start, seconds, confidence=0.9, tip=(0.5, 0.5), velocity=0.0):
    actions = []
    for t in np.arange(start, start + seconds, 1 / 30):
        actions += controller.update(float(t), intent, confidence, tip, velocity)
    return actions


def test_failsafe_is_switched_on() -> None:
    mouse = FakeMouse()
    PointerController(mouse, CONTROL)
    assert mouse.FAILSAFE is True


def test_active_box_maps_to_screen_corners() -> None:
    controller = PointerController(FakeMouse(), CONTROL)
    x0, y0, x1, y1 = CONTROL["active_box"]
    np.testing.assert_allclose(controller.screen_point(x0, y0), [0, 0])
    np.testing.assert_allclose(controller.screen_point(x1, y1), [999, 499])
    np.testing.assert_allclose(controller.screen_point(-5, 9), [0, 499])     # clamped


def test_one_click_per_episode_after_holding() -> None:
    mouse = FakeMouse()
    controller = PointerController(mouse, CONTROL)
    run_intent(controller, "left_click", 0.0, CONTROL["min_hold_seconds"] * 0.5)
    assert mouse.kinds() == []                                # not held long enough yet
    run_intent(controller, "left_click", CONTROL["min_hold_seconds"] * 0.5, 2.0)
    assert mouse.kinds() == ["click"]                         # exactly one click


def test_low_confidence_never_clicks() -> None:
    mouse = FakeMouse()
    controller = PointerController(mouse, CONTROL)
    run_intent(controller, "left_click", 0.0, 2.0, confidence=CONTROL["confidence_threshold"] - 0.1)
    assert mouse.kinds() == []


def test_click_cooldown() -> None:
    mouse = FakeMouse()
    controller = PointerController(mouse, CONTROL)
    run_intent(controller, "left_click", 0.0, 0.5)
    run_intent(controller, "idle", 0.5, 0.05)
    run_intent(controller, "right_click", 0.55, 0.4)          # too soon after the first click
    assert mouse.kinds() == ["click"]
    run_intent(controller, "idle", 0.95, 0.05)
    run_intent(controller, "right_click", 1.0, 0.5)
    assert mouse.log[-1] == ("click", "right")


def test_drag_is_released_when_the_intent_changes() -> None:
    mouse = FakeMouse()
    controller = PointerController(mouse, CONTROL)
    run_intent(controller, "drag", 0.0, 1.0)
    assert mouse.kinds() == ["down"]
    run_intent(controller, "idle", 1.0, 0.1)
    assert mouse.kinds() == ["down", "up"]


def test_scroll_direction_follows_the_hand() -> None:
    mouse = FakeMouse()
    controller = PointerController(mouse, CONTROL)
    run_intent(controller, "scroll", 0.0, 1.0, velocity=0.2)   # hand moving down
    scrolls = [entry[1] for entry in mouse.log if entry[0] == "scroll"]
    assert scrolls and all(amount < 0 for amount in scrolls)


def test_cursor_moves_only_for_move_and_drag() -> None:
    mouse = FakeMouse()
    controller = PointerController(mouse, CONTROL)
    run_intent(controller, "confused", 0.0, 0.5)
    assert not any(entry[0] == "move" for entry in mouse.log)
    run_intent(controller, "move", 0.5, 0.5)
    assert any(entry[0] == "move" for entry in mouse.log)


# ----------------------------------------------------------------------
# Overlay
# ----------------------------------------------------------------------


def test_overlay_renders_empty_and_full_states() -> None:
    demo = CONFIG["demo"]
    empty = render(None, None, LiveState(), OverlayInfo(), demo["display_height"], demo["panel_width"])
    assert empty.shape[0] == demo["display_height"]
    full = LiveState(raw_label="move", raw_confidence=0.8, probabilities={"move": 0.8, "idle": 0.2},
                     displayed="move", displayed_confidence=0.75, gaze_zone=4,
                     next_actions=[("left_click", 0.6), ("confused", 0.2), ("right_click", 0.1)])
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    canvas = render(image, None, full, OverlayInfo(control=True, truth="move", actions=["left click"]),
                    demo["display_height"], demo["panel_width"])
    assert canvas.shape == (demo["display_height"], 960 + demo["panel_width"], 3)


# ----------------------------------------------------------------------
# End to end: train on 2 fake people, replay an unseen third through the live app
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_data(tmp_path_factory):
    from src.dataset.build_dataset import build
    from src.dataset.synthetic import generate_dataset

    root = tmp_path_factory.mktemp("demo")
    generate_dataset(CONFIG, root, n_participants=3, reps=2, sequence_reps=1, seed=11)
    frames, windows = build(root / "raw", root / "calibration", root / "processed", CONFIG)
    return root, frames, windows


def test_replay_of_an_unseen_person_through_the_live_app(synthetic_data) -> None:
    from src.calibration.gaze_mapping import load_calibration
    from src.demo.live_demo import DemoApp, ReplayStream, replay_agreement, run_loop
    from src.demo.train_demo import DEMO_MODALITIES, build_demo_bundle

    root, frames, windows = synthetic_data
    test_person = "SYN03"
    keep = windows["meta_participant"] != test_person
    bundle = build_demo_bundle(windows[keep], frames[frames["meta_participant"] != test_person],
                               CONFIG, "random_forest", quick=True)
    assert set(bundle["intent"]) == set(DEMO_MODALITIES)
    assert bundle["markov"] is not None and bundle["participants"] == ["SYN01", "SYN02"]

    app = DemoApp(bundle, CONFIG, "all", load_calibration(root / "calibration", test_person))
    stream = ReplayStream(root / "raw" / f"{test_person}_S1_trials.parquet", pace=False)
    history = run_loop(app, stream, show=False)
    agreement = replay_agreement(history)
    assert agreement is not None and agreement > 0.8          # easy fake data, unseen person

    # Switching modality live works too.
    app.set_modality("gaze")
    stream = ReplayStream(root / "raw" / f"{test_person}_S1_trials.parquet", pace=False)
    assert len(run_loop(app, stream, show=False, max_frames=60)) == 60


def test_replay_agreement_skips_the_first_second_and_breaks() -> None:
    from src.demo.live_demo import replay_agreement

    history = [("(ready)", None)] * 10 + [("move", "idle")] * 30 + [("move", "move")] * 60
    assert replay_agreement(history) == 1.0

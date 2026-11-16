"""Tests for the gesture app: pinch detection, calibration, action engine, replay."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.app.calibrate_pinch import thresholds_for_phases
from src.app.engine import ActionEngine, ActionLog, DryRunBackend, FailSafeTriggered
from src.app.pinch import (
    PinchDetector,
    PinchThresholds,
    load_thresholds,
    save_thresholds,
    thresholds_from_samples,
)
from src.app.settings import load_app_config
from src.config import load_config

APP = load_app_config()
PINCH = APP["pinch"]
THRESHOLDS = {"index": PinchThresholds(0.25, 0.35), "middle": PinchThresholds(0.25, 0.35)}
FPS = 30


def frames(seconds: float, start: float = 0.0):
    return np.arange(start, start + seconds, 1 / FPS)


# ----------------------------------------------------------------------
# Pinch detector
# ----------------------------------------------------------------------


def run_detector(detector, distances, present=None, start=0.0):
    taps = []
    for i, distance in enumerate(distances):
        ok = True if present is None else present[i]
        tap = detector.update(start + i / FPS, ok, distance)
        if tap:
            taps.append(tap)
    return taps


def test_quick_pinch_is_one_tap() -> None:
    detector = PinchDetector("index", THRESHOLDS["index"], PINCH)
    taps = run_detector(detector, [0.6] * 5 + [0.1] * 6 + [0.6] * 5)   # closed for 0.2 s
    assert len(taps) == 1 and taps[0].finger == "index"
    assert taps[0].duration == pytest.approx(0.2, abs=0.04)
    assert taps[0].min_distance == pytest.approx(0.1)


def test_long_hold_is_not_a_tap() -> None:
    detector = PinchDetector("index", THRESHOLDS["index"], PINCH)
    assert run_detector(detector, [0.6] * 5 + [0.1] * 30 + [0.6] * 5) == []   # 1 s hold = drag-like


def test_one_frame_dip_is_noise() -> None:
    detector = PinchDetector("index", THRESHOLDS["index"], PINCH)
    assert run_detector(detector, [0.6, 0.6, 0.1, 0.6, 0.6]) == []


def test_hysteresis_prevents_double_clicks() -> None:
    """Hovering between close (0.25) and open (0.35) must not create extra taps."""
    detector = PinchDetector("index", THRESHOLDS["index"], PINCH)
    wobble = [0.6] * 3 + [0.1] * 4 + [0.3, 0.2, 0.31, 0.22, 0.33] + [0.6] * 3
    assert len(run_detector(detector, wobble)) == 1


def test_short_tracking_gap_keeps_the_pinch() -> None:
    detector = PinchDetector("index", THRESHOLDS["index"], PINCH)
    distances = [0.6] * 3 + [0.1] * 3 + [0.0] * 2 + [0.1] * 2 + [0.6] * 3
    present = [True] * 6 + [False] * 2 + [True] * 5             # hand lost for 2 frames
    assert len(run_detector(detector, distances, present)) == 1


def test_long_tracking_gap_cancels_the_pinch() -> None:
    detector = PinchDetector("index", THRESHOLDS["index"], PINCH)
    distances = [0.6] * 3 + [0.1] * 3 + [0.0] * 12 + [0.6] * 3
    present = [True] * 6 + [False] * 12 + [True] * 3            # hand lost for 0.4 s
    assert run_detector(detector, distances, present) == []


def test_open_must_be_above_close() -> None:
    with pytest.raises(ValueError):
        PinchDetector("index", PinchThresholds(0.3, 0.2), PINCH)


# ----------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------


def test_thresholds_sit_between_pinched_and_relaxed() -> None:
    rng = np.random.default_rng(0)
    relaxed = rng.normal(0.6, 0.03, 100)
    pinched = rng.normal(0.08, 0.01, 100)
    t = thresholds_from_samples(relaxed, pinched, APP["pinch_calibration"])
    assert 0.08 < t.close < t.open < 0.6
    gap = np.percentile(relaxed, 5) - np.median(pinched)
    assert t.close == pytest.approx(np.median(pinched) + 0.40 * gap)


def test_calibration_fails_when_pinch_is_not_visible() -> None:
    with pytest.raises(ValueError, match="too similar"):
        thresholds_from_samples(np.full(50, 0.3), np.full(50, 0.25), APP["pinch_calibration"])
    with pytest.raises(ValueError, match="Too few"):
        thresholds_from_samples(np.full(3, 0.6), np.full(3, 0.1), APP["pinch_calibration"])


def test_phase_calibration_warns_about_cross_pinching() -> None:
    samples = {
        "open": {"index": [0.6] * 30, "middle": [0.7] * 30},
        "point": {"index": [0.5] * 30, "middle": [0.6] * 30},
        "pinch_index": {"index": [0.08] * 30, "middle": [0.5] * 30},
        "pinch_middle": {"index": [0.1] * 30, "middle": [0.08] * 30},   # index closes too
    }
    thresholds, warnings = thresholds_for_phases(samples, APP["pinch_calibration"])
    assert set(thresholds) == {"index", "middle"}
    assert len(warnings) == 1 and "index finger also touches" in warnings[0]


def test_thresholds_round_trip(tmp_path) -> None:
    path = save_thresholds(THRESHOLDS, tmp_path / "P01.json")
    assert load_thresholds(path) == THRESHOLDS
    assert load_thresholds(tmp_path / "missing.json") is None


# ----------------------------------------------------------------------
# Action engine
# ----------------------------------------------------------------------


def frame_row(index=0.6, middle=0.6, hand=True, tip_y=0.5, two_fingers=False) -> dict:
    angle = 170.0 if two_fingers else 90.0      # finger joint angle: 180 = straight
    return {"hand_present": float(hand), "hand_pinch_index": index, "hand_pinch_middle": middle,
            "hand_index_tip_y": tip_y, "hand_angle_index": angle, "hand_angle_middle": angle}


def live(displayed=None, confidence=0.0, click_probability=None):
    probabilities = {}
    if click_probability is not None:
        probabilities = {"left_click": click_probability, "right_click": 0.0, "move": 1 - click_probability}
    return SimpleNamespace(predicted_now=click_probability is not None, probabilities=probabilities,
                           displayed=displayed, displayed_confidence=confidence)


def make_engine(armed=True, config=APP):
    backend = DryRunBackend()
    engine = ActionEngine(config, THRESHOLDS, backend, ActionLog(None), "dry-run")
    if armed:
        engine.set_armed(True, 0.0, "test")
    return engine, backend


def pinch(engine, finger, start, gate, closed_frames=6):
    """Feed a quick pinch of one finger, then 0.3 s of open hand."""
    actions = []
    sequence = [0.6] * 3 + [0.1] * closed_frames + [0.6] * 10
    for i, distance in enumerate(sequence):
        row = frame_row(index=distance if finger == "index" else 0.6,
                        middle=distance if finger == "middle" else 0.6)
        actions += engine.update(start + i / FPS, row, live(click_probability=gate))
    return actions


def test_index_pinch_with_open_gate_left_clicks() -> None:
    engine, backend = make_engine()
    pinch(engine, "index", 1.0, gate=0.9)
    assert backend.calls == [("click", "left")]


def test_middle_pinch_right_clicks() -> None:
    engine, backend = make_engine()
    pinch(engine, "middle", 1.0, gate=0.9)
    assert backend.calls == [("click", "right")]


def test_closed_gate_blocks_the_click_and_logs_it() -> None:
    """A pinch while the classifier says 'move' is not a click (the Midas-touch guard)."""
    engine, backend = make_engine()
    pinch(engine, "index", 1.0, gate=0.05)
    assert backend.calls == []
    assert any(row["event"] == "click_rejected" for row in engine.log.rows)


def test_two_quick_pinches_are_two_clicks() -> None:
    engine, backend = make_engine()
    pinch(engine, "index", 1.0, gate=0.9)
    pinch(engine, "index", 2.0, gate=0.9)
    assert backend.calls == [("click", "left"), ("click", "left")]


def test_overlapping_pinches_keep_the_tighter_one() -> None:
    engine, backend = make_engine()
    sequence = [(0.6, 0.6)] * 3 + [(0.15, 0.05)] * 6 + [(0.6, 0.6)] * 10   # middle pinch is tighter
    for i, (index, middle) in enumerate(sequence):
        engine.update(1.0 + i / FPS, frame_row(index=index, middle=middle), live(click_probability=0.9))
    assert backend.calls == [("click", "right")]


def test_paused_engine_does_nothing() -> None:
    engine, backend = make_engine(armed=False)
    pinch(engine, "index", 1.0, gate=0.9)
    assert backend.calls == []


def test_disabled_action_is_never_performed() -> None:
    config = {**APP, "enabled_actions": ["scroll"]}
    engine, backend = make_engine(config=config)
    pinch(engine, "index", 1.0, gate=0.9)
    assert backend.calls == []


def scroll_session(engine, tip_positions, start=1.0, two_fingers=True):
    """Hold 'scroll' long enough to enter, then move the fingertip through ``tip_positions``."""
    for i in range(15):                                   # 0.5 s at the neutral height
        engine.update(start + i / FPS, frame_row(tip_y=0.5, two_fingers=True), live("scroll", 0.9))
    t = start + 15 / FPS
    for tip_y in tip_positions:
        engine.update(t, frame_row(tip_y=tip_y, two_fingers=two_fingers), live("scroll", 0.9))
        t += 1 / FPS
    return t


def test_fingers_above_neutral_scroll_up_below_scroll_down() -> None:
    engine, backend = make_engine()
    scroll_session(engine, [0.40] * 30)                    # fingers 0.1 above neutral for 1 s
    up = [amount for kind, amount in backend.calls if kind == "scroll"]
    assert up and all(amount > 0 for amount in up)
    expected_lines = APP["scroll"]["gain"] * (0.1 - APP["scroll"]["dead_zone"]) * 1.0
    assert sum(up) == pytest.approx(expected_lines, abs=3)

    engine, backend = make_engine()
    scroll_session(engine, [0.60] * 30)
    assert all(amount < 0 for kind, amount in backend.calls if kind == "scroll")


def test_dead_zone_does_not_scroll() -> None:
    engine, backend = make_engine()
    scroll_session(engine, [0.49, 0.51] * 15)
    assert backend.calls == []


def test_scroll_stops_when_the_two_finger_shape_is_gone() -> None:
    engine, backend = make_engine()
    scroll_session(engine, [0.40] * 5 + [0.40] * 20, two_fingers=False)
    assert not engine.status.scroll.active


def test_scroll_waits_for_the_two_finger_shape() -> None:
    engine, _ = make_engine()
    for i in range(30):                         # classifier says scroll, but fingers are curled
        engine.update(1 + i / FPS, frame_row(two_fingers=False), live("scroll", 0.9))
    assert not engine.status.scroll.active
    engine.update(2.0, frame_row(two_fingers=True), live("scroll", 0.9))
    assert engine.status.scroll.active


def test_slightly_bent_fingers_still_count_as_up() -> None:
    engine, _ = make_engine()
    for i in range(20):
        row = {**frame_row(), "hand_angle_index": 150.0, "hand_angle_middle": 145.0}
        engine.update(1 + i / FPS, row, live("scroll", 0.9))
    assert engine.status.scroll.active


def test_no_clicks_while_scrolling() -> None:
    engine, backend = make_engine()
    t = scroll_session(engine, [0.5] * 5)
    for i, distance in enumerate([0.6] * 3 + [0.1] * 6 + [0.6] * 10):
        engine.update(t + i / FPS, {**frame_row(index=distance, tip_y=0.5, two_fingers=True)},
                      live("scroll", 0.9, click_probability=0.9))
    assert not any(kind == "click" for kind, *_ in backend.calls)


def test_invert_scroll_direction() -> None:
    config = {**APP, "scroll": {**APP["scroll"], "invert": True}}
    engine, backend = make_engine(config=config)
    scroll_session(engine, [0.40] * 30)
    assert all(amount < 0 for kind, amount in backend.calls if kind == "scroll")


def test_palm_toggles_once_per_palm() -> None:
    engine, _ = make_engine(armed=False)
    for i in range(int(4 * FPS)):                           # palm held for 4 s
        engine.update(i / FPS, frame_row(), live("cancel", 0.9))
    assert engine.status.armed is True                      # toggled once, not back and forth
    for i in range(10):                                     # palm lowered
        engine.update(4 + i / FPS, frame_row(), live("idle", 0.9))
    for i in range(int(1.5 * FPS)):                         # palm shown again
        engine.update(5 + i / FPS, frame_row(), live("cancel", 0.9))
    assert engine.status.armed is False


def test_failsafe_pauses_the_engine() -> None:
    class CornerMouse(DryRunBackend):
        def click(self, button):
            raise FailSafeTriggered()

    engine = ActionEngine(APP, THRESHOLDS, CornerMouse(), ActionLog(None), "live")
    engine.set_armed(True, 0.0, "test")
    pinch(engine, "index", 1.0, gate=0.9)
    assert engine.status.armed is False


def test_log_file_is_written(tmp_path) -> None:
    log = ActionLog(tmp_path / "log.csv")
    engine = ActionEngine(APP, THRESHOLDS, DryRunBackend(), log, "dry-run")
    engine.set_armed(True, 0.0, "test")
    pinch(engine, "index", 1.0, gate=0.9)
    log.close()
    text = (tmp_path / "log.csv").read_text()
    assert text.splitlines()[0] == "time_s,event,detail,gate,mode"
    assert "left_click" in text


# ----------------------------------------------------------------------
# End to end: replay an unseen synthetic person through the app
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    from src.dataset.build_dataset import build
    from src.dataset.synthetic import generate_dataset

    config = load_config()
    root = tmp_path_factory.mktemp("app")
    generate_dataset(config, root, n_participants=3, reps=2, sequence_reps=0, seed=21)
    frames, windows = build(root / "raw", root / "calibration", root / "processed", config)
    return config, root, frames, windows


def test_replay_clicks_and_scrolls_only_when_intended(synthetic) -> None:
    from src.app.run_app import AppRunner
    from src.calibration.gaze_mapping import load_calibration
    from src.demo.live_demo import ReplayStream
    from src.demo.train_demo import build_demo_bundle

    config, root, frames, windows = synthetic
    test_person = "SYN03"
    bundle = build_demo_bundle(windows[windows["meta_participant"] != test_person],
                               None, config, "random_forest", quick=True)
    engine = ActionEngine(APP, {"index": PinchThresholds(0.25, 0.35), "middle": PinchThresholds(0.25, 0.35)},
                          DryRunBackend(), ActionLog(None), "dry-run", palm_toggle=False)
    engine.set_armed(True, 0.0, "test")
    runner = AppRunner(bundle, config, APP, engine, load_calibration(root / "calibration", test_person))
    stream = ReplayStream(root / "raw" / f"{test_person}_S1_trials.parquet", pace=False)

    by_intent: dict[str, list[str]] = {}
    for row in stream.rows:
        item = stream.next()
        _, actions = runner.step(*item, draw=False)
        for action in actions:
            by_intent.setdefault(row["meta_intent"], []).append(action.split()[0])

    assert by_intent.get("left_click", []).count("left_click") >= 1
    assert by_intent.get("right_click", []).count("right_click") >= 1
    assert "scroll" in by_intent.get("scroll", [])
    for intent in ("idle", "move", "confused", "cancel", "drag"):
        assert not any(a.endswith("click") for a in by_intent.get(intent, [])), intent


def test_app_settings_load() -> None:
    assert set(APP["enabled_actions"]) == {"left_click", "right_click", "scroll"}
    assert APP["pinch"]["default_open"] > APP["pinch"]["default_close"]


# ----------------------------------------------------------------------
# No key presses needed (macOS OpenCV windows often ignore the keyboard)
# ----------------------------------------------------------------------


def test_pinch_calibration_starts_by_itself(synthetic) -> None:
    from src.app.calibrate_pinch import PHASES, run
    from src.demo.live_demo import ReplayStream

    config, root, _, _ = synthetic
    stream = ReplayStream(root / "raw" / "SYN01_S1_trials.parquet", pace=False)
    samples = run(config, APP, stream, show=False)
    assert samples is not None                         # no SPACE was pressed
    assert all(len(samples[phase]["index"]) > 0 for phase, _ in PHASES)


def test_pinch_calibration_waits_for_a_hand(synthetic) -> None:
    from src.app.calibrate_pinch import run
    from src.demo.live_demo import ReplayStream

    config, root, _, _ = synthetic
    stream = ReplayStream(root / "raw" / "SYN01_S1_trials.parquet", pace=False)
    for row in stream.rows:
        row["raw_hand"] = None                         # nobody in front of the camera
    assert run(config, APP, stream, show=False) is None   # stream ended, never started


class TypedCommands:
    """Stands in for TerminalCommands: returns scripted lines at given frames."""

    def __init__(self, script: dict[int, list[str]]) -> None:
        self.script, self.calls = script, 0

    def poll(self) -> list[str]:
        self.calls += 1
        return self.script.get(self.calls, [])


def test_enter_in_terminal_arms_and_pauses(synthetic) -> None:
    from src.app.run_app import AppRunner, run_loop
    from src.demo.live_demo import ReplayStream
    from src.demo.train_demo import build_demo_bundle

    config, root, _, windows = synthetic
    bundle = build_demo_bundle(windows, None, config, "random_forest", quick=True)
    engine = ActionEngine(APP, THRESHOLDS, DryRunBackend(), ActionLog(None), "dry-run", palm_toggle=False)
    runner = AppRunner(bundle, config, APP, engine)
    stream = ReplayStream(root / "raw" / "SYN01_S1_trials.parquet", pace=False)

    run_loop(runner, stream, show=False, max_frames=10, commands=TypedCommands({3: [""]}))
    assert engine.status.armed is True
    run_loop(runner, stream, show=False, max_frames=10, commands=TypedCommands({2: [""]}))
    assert engine.status.armed is False

    commands = TypedCommands({4: ["q"]})
    run_loop(runner, stream, show=False, max_frames=100, commands=commands)
    assert commands.calls == 4                         # "q" + Enter stopped the loop


def test_toggle_is_reported_in_terminal(synthetic, capsys) -> None:
    from src.app.run_app import AppRunner, run_loop
    from src.demo.live_demo import ReplayStream
    from src.demo.train_demo import build_demo_bundle

    config, root, _, windows = synthetic
    bundle = build_demo_bundle(windows, None, config, "random_forest", quick=True)
    engine = ActionEngine(APP, THRESHOLDS, DryRunBackend(), ActionLog(None), "dry-run", palm_toggle=False)
    runner = AppRunner(bundle, config, APP, engine)
    stream = ReplayStream(root / "raw" / "SYN01_S1_trials.parquet", pace=False)
    run_loop(runner, stream, show=False, max_frames=5, commands=TypedCommands({2: [""]}))
    assert "ARMED (Enter in Terminal)" in capsys.readouterr().out


def test_narrow_thresholds_are_widened() -> None:
    from src.app.pinch import widen

    out = widen({"index": PinchThresholds(0.24, 0.28), "middle": PinchThresholds(0.31, 0.42)}, 0.08)
    assert out["index"].open == pytest.approx(0.32)      # P01's narrow band, widened
    assert out["middle"] == PinchThresholds(0.31, 0.42)  # already wide enough: unchanged


def test_scroll_survives_bent_fingers_but_needs_straight_ones_to_start() -> None:
    engine, _ = make_engine()
    scroll_state = live("scroll", 0.9)
    bent = {**frame_row(two_fingers=True), "hand_angle_index": 125.0, "hand_angle_middle": 125.0}
    for t in np.arange(0.0, 1.0, 1 / 30):                 # bent fingers: never starts
        engine.update(t, bent, scroll_state)
    assert not engine.status.scroll.active
    for t in np.arange(1.0, 2.0, 1 / 30):                 # straight fingers: starts
        engine.update(t, frame_row(two_fingers=True), scroll_state)
    assert engine.status.scroll.active
    for t in np.arange(2.0, 4.0, 1 / 30):                 # bends while scrolling: keeps going
        engine.update(t, bent, scroll_state)
    assert engine.status.scroll.active
    curled = {**frame_row(), "hand_angle_index": 90.0, "hand_angle_middle": 90.0}
    for t in np.arange(4.0, 5.0, 1 / 30):                 # fingers curled: ends
        engine.update(t, curled, live("idle", 0.9))
    assert not engine.status.scroll.active


# ----------------------------------------------------------------------
# Move: the cursor follows the palm (optional)
# ----------------------------------------------------------------------

MOVE = APP["move"]


def run_pointer(controller, path, start=0.0, hold=False, cursor=(0.5, 0.5)):
    """Feed palm positions (one per frame); returns the cursor positions sent."""
    state = {"cursor": cursor}
    sent = []
    for i, position in enumerate(path):
        target = controller.update(start + i / FPS, position, hold, lambda: state["cursor"])
        if target is not None:
            state["cursor"] = target
            sent.append(target)
    return sent


def glide(x0, x1, seconds, y=0.5):
    return [(x, y) for x in np.linspace(x0, x1, int(seconds * FPS))]


def test_hand_to_the_users_right_moves_the_cursor_right() -> None:
    from src.app.pointer import PointerController

    # The camera image is not mirrored: the user's right is a SMALLER image x.
    sent = run_pointer(PointerController(MOVE), glide(0.6, 0.4, 1.0))
    assert sent[-1][0] > 0.6 and sent[-1][1] == pytest.approx(0.5, abs=0.01)


def test_still_hand_does_not_move_the_cursor() -> None:
    from src.app.pointer import PointerController

    rng = np.random.default_rng(0)
    tremor = [(0.5 + rng.normal(0, 0.0003), 0.5 + rng.normal(0, 0.0003)) for _ in range(90)]
    assert run_pointer(PointerController(MOVE), tremor) == []


def test_fast_hand_travels_further_than_slow_hand() -> None:
    from src.app.pointer import PointerController

    rest = [(0.45, 0.5)] * 20
    slow = run_pointer(PointerController(MOVE), glide(0.50, 0.45, 2.0) + rest, cursor=(0.2, 0.5))
    fast = run_pointer(PointerController(MOVE), glide(0.65, 0.45, 0.25) + rest, cursor=(0.2, 0.5))
    slow_per_unit, fast_per_unit = (slow[-1][0] - 0.2) / 0.05, (fast[-1][0] - 0.2) / 0.20
    assert slow_per_unit == pytest.approx(MOVE["gain_slow"], rel=0.15)
    assert fast_per_unit > 1.4 * slow_per_unit


def test_no_jump_after_a_hold_or_when_the_hand_returns() -> None:
    from src.app.pointer import PointerController

    controller = PointerController(MOVE)
    sent = run_pointer(controller, glide(0.6, 0.5, 1.0) + [(0.5, 0.5)] * 15)
    resting = sent[-1]
    # hold (pinch) while the hand drifts away, then release at the new place
    assert run_pointer(controller, glide(0.5, 0.3, 0.5), start=2.0, hold=True, cursor=resting) == []
    assert run_pointer(controller, [(0.3, 0.5)] * 20, start=2.5, cursor=resting) == []
    # hand leaves the view and comes back somewhere else
    assert run_pointer(controller, [None] * 20 + [(0.8, 0.2)] * 20, start=4.0, cursor=resting) == []


def test_pinch_start_steps_back_to_before_the_drift() -> None:
    from src.app.pointer import PointerController

    controller = PointerController(MOVE)
    before = run_pointer(controller, glide(0.6, 0.5, 1.0) + [(0.5, 0.5)] * 15)[-1]
    drift = run_pointer(controller, glide(0.5, 0.49, 0.1), start=1.5, cursor=before)     # fingers closing
    assert drift and drift[-1] != before
    back = run_pointer(controller, [(0.49, 0.5)], start=1.6, hold=True, cursor=drift[-1])
    assert back == [pytest.approx(before, abs=1e-6)]


def test_cursor_stays_out_of_the_corners() -> None:
    from src.app.pointer import PointerController

    sent = run_pointer(PointerController(MOVE), glide(0.9, 0.1, 0.5) + glide(0.1, 0.1, 0.2), cursor=(0.9, 0.5))
    assert max(x for x, _ in sent) == pytest.approx(1 - MOVE["edge_margin"])


def move_engine():
    backend = DryRunBackend()
    engine = ActionEngine({**APP, "enabled_actions": [*APP["enabled_actions"], "move"]}, THRESHOLDS,
                          backend, ActionLog(None), "dry-run")
    engine.set_armed(True, 0.0, "test")
    return engine, backend


def moves(backend):
    return [call for call in backend.calls if call[0] == "move"]


def test_move_is_off_by_default() -> None:
    engine, backend = make_engine()
    for i, position in enumerate(glide(0.6, 0.4, 1.0)):
        engine.update(i / FPS, frame_row(), live(), position)
    assert engine.pointer is None and moves(backend) == []


def test_engine_moves_only_when_armed() -> None:
    engine, backend = move_engine()
    for i, position in enumerate(glide(0.6, 0.4, 1.0)):
        engine.update(i / FPS, frame_row(), live(), position)
    assert len(moves(backend)) > 10 and backend.cursor[0] > 0.6
    engine.set_armed(False, 1.0, "test")
    count = len(moves(backend))
    for i, position in enumerate(glide(0.4, 0.6, 1.0)):
        engine.update(1.0 + i / FPS, frame_row(), live(), position)
    assert len(moves(backend)) == count


def test_cursor_holds_still_during_a_click() -> None:
    engine, backend = move_engine()
    for i in range(30):                                   # hand at rest
        engine.update(i / FPS, frame_row(), live(click_probability=0.9), (0.5, 0.5))
    # pinch while the palm drifts, then the hand rests: the cursor must not follow the
    # drift, the click still happens, and there is no jump afterwards
    actions, sequence = [], [0.1] * 6 + [0.6] * 20
    for i, distance in enumerate(sequence):
        actions += engine.update(1.0 + i / FPS, frame_row(index=distance), live(click_probability=0.9),
                                 (0.5 - 0.004 * min(i, 6), 0.5))
    assert [a.split()[0] for a in actions] == ["left_click"]
    assert moves(backend) == [] and backend.cursor == (0.5, 0.5)


def test_cursor_holds_still_while_scrolling() -> None:
    engine, backend = move_engine()
    for i in range(30):
        engine.update(i / FPS, frame_row(two_fingers=True), live("scroll", 0.9), (0.5, 0.5))
    assert engine.status.scroll.active
    count = len(moves(backend))
    for i in range(30):                                   # fingers and palm go up: scroll, no cursor move
        engine.update(1.0 + i / FPS, frame_row(two_fingers=True, tip_y=0.5 - 0.004 * i),
                      live("scroll", 0.9), (0.5, 0.5 - 0.004 * i))
    assert len(moves(backend)) == count
    assert any(call[0] == "scroll" for call in backend.calls)


def test_cursor_waits_in_the_scroll_pose_and_says_why() -> None:
    engine, backend = move_engine()
    two_up = {**frame_row(two_fingers=True), "hand_angle_ring": 80.0, "hand_angle_pinky": 80.0}
    open_hand = {**frame_row(two_fingers=True), "hand_angle_ring": 170.0, "hand_angle_pinky": 170.0}
    for i, position in enumerate(glide(0.6, 0.4, 1.0)):      # two fingers up: no cursor movement
        engine.update(i / FPS, two_up, live(), position)
    assert moves(backend) == []
    assert [row["detail"] for row in engine.log.rows if row["event"] == "cursor_hold"] == ["scroll pose"]
    for i, position in enumerate(glide(0.4, 0.6, 1.0)):      # open hand: moves again
        engine.update(1.5 + i / FPS, open_hand, live(), position)
    assert len(moves(backend)) > 10


def test_thumb_resting_near_a_finger_does_not_stop_the_cursor() -> None:
    engine, backend = move_engine()
    near = THRESHOLDS["index"].open - 0.02                   # inside the hysteresis band, never closed
    for i, position in enumerate(glide(0.6, 0.4, 1.0)):
        engine.update(i / FPS, frame_row(index=near, middle=near), live(), position)
    assert len(moves(backend)) > 10

"""Tests for next-action prediction: transitions, no peeking, metrics, hybrid, end to end."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features.frame_features import frame_feature_names
from src.sequence.markov import START
from src.sequence.next_action import (
    add_current_action,
    ambiguous_contexts,
    choose_weight,
    combine,
    extract_transitions,
    lead_window,
    run,
    top_k_accuracy,
)

CONFIG = load_config()
STATES = CONFIG["intents"]


def sequence_frames(tasks: list[list[str]], participant: str = "P1", step_seconds: float = 2.0) -> pd.DataFrame:
    """A per-frame table of sequence tasks at 30 fps, every feature 0 except validity flags."""
    rows, time_ms = [], 0.0
    for trial, steps in enumerate(tasks):
        for step, intent in enumerate(steps):
            for _ in range(int(step_seconds * 30)):
                row = {name: 0.0 for name in frame_feature_names()}
                row.update({"hand_present": 1.0, "face_present": 1.0, "gaze_valid": 1.0,
                            "hand_index_tip_x": step / 10})      # a marker of WHICH step a frame is in
                row.update({"meta_participant": participant, "meta_session": "S2",
                            "meta_session_type": "sequence", "meta_trial": trial, "meta_step": step,
                            "meta_task": "t", "meta_phase": "active", "meta_intent": intent,
                            "meta_timestamp_ms": time_ms, "meta_synthetic": True})
                rows.append(row)
                time_ms += 1000 / 30
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Transitions
# ----------------------------------------------------------------------


def test_transitions_have_previous_current_and_next() -> None:
    table = extract_transitions(sequence_frames([["move", "left_click", "idle"]]), CONFIG)
    assert table[["prev_action", "current_action", "next_action"]].values.tolist() == [
        [START, "move", "left_click"],
        ["move", "left_click", "idle"],
    ]


def test_lead_window_never_contains_the_next_action() -> None:
    frames = sequence_frames([["move", "left_click"]])
    first_step = frames[frames["meta_step"] == 0]
    next_start = frames.loc[frames["meta_step"] == 1, "meta_timestamp_ms"].min()
    window = lead_window(first_step, next_start, 1.0)
    assert (window["meta_timestamp_ms"] < next_start).all()
    assert len(window) == 30                                  # the last 1 s at 30 fps

    # Through the whole pipeline: the step marker of every lead frame is step 0.
    table = extract_transitions(frames, CONFIG)
    assert table.loc[0, "hand_index_tip_x_max"] == pytest.approx(0.0)


def test_short_steps_are_skipped() -> None:
    frames = sequence_frames([["move", "left_click"]], step_seconds=0.2)   # 6 frames per step
    assert len(extract_transitions(frames, CONFIG)) == 0


def test_current_action_is_one_hot_encoded() -> None:
    X = pd.DataFrame({"hand_a": [1.0, 2.0]})
    out = add_current_action(X, pd.Series(["move", "drag"]), STATES)
    assert out["cur_move"].tolist() == [1.0, 0.0]
    assert out["cur_drag"].tolist() == [0.0, 1.0]
    assert out.filter(like="cur_").sum(axis=1).tolist() == [1.0, 1.0]


def test_ambiguous_contexts() -> None:
    table = pd.DataFrame({
        "prev_action": ["move", "move", "a", "a"],
        "current_action": ["right_click", "right_click", "b", "b"],
        "next_action": ["move", "cancel", "c", "c"],
    })
    assert ambiguous_contexts(table).tolist() == [True, True, False, False]


# ----------------------------------------------------------------------
# Metrics and the hybrid
# ----------------------------------------------------------------------


def test_top_k_accuracy() -> None:
    states = ["a", "b", "c"]
    probabilities = np.array([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2], [0.5, 0.3, 0.2]])
    y = np.array(["a", "b", "c"])
    assert top_k_accuracy(probabilities, y, states, 1) == pytest.approx(1 / 3)
    assert top_k_accuracy(probabilities, y, states, 2) == pytest.approx(2 / 3)
    assert top_k_accuracy(probabilities, y, states, 3) == pytest.approx(1.0)


def test_combine_extremes() -> None:
    markov = np.array([[0.9, 0.1]])
    classifier = np.array([[0.2, 0.8]])
    np.testing.assert_allclose(combine(markov, classifier, 1.0), markov, atol=1e-6)
    np.testing.assert_allclose(combine(markov, classifier, 0.0), classifier, atol=1e-6)
    np.testing.assert_allclose(combine(markov, classifier, 0.5).sum(), 1.0)


def test_choose_weight_trusts_the_better_source() -> None:
    states = ["a", "b"]
    y = np.array(["a", "b"] * 20)
    right = np.array([[0.9, 0.1], [0.1, 0.9]] * 20)
    useless = np.full((40, 2), 0.5)
    weights = [0.0, 0.5, 1.0]
    assert choose_weight(right, useless, y, states, weights) == 1.0    # Markov is right
    assert choose_weight(useless, right, y, states, weights) == 0.0    # classifier is right


# ----------------------------------------------------------------------
# End to end on synthetic recordings
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_frames(tmp_path_factory) -> pd.DataFrame:
    from src.dataset.build_dataset import build
    from src.dataset.synthetic import generate_dataset

    root = tmp_path_factory.mktemp("seq")
    generate_dataset(CONFIG, root, n_participants=3, reps=1, sequence_reps=1, seed=5)
    frames, _ = build(root / "raw", root / "calibration", root / "processed", CONFIG)
    return frames


def test_full_run_on_synthetic_sequences(synthetic_frames, tmp_path: Path) -> None:
    outputs = run(synthetic_frames, CONFIG, quick=True, experiment="unit", synthetic=True,
                  results_dir=tmp_path, figures_dir=tmp_path)
    summary = outputs["summary"]
    methods = set(summary.index)
    assert {"baseline", "markov1", "markov2", "hybrid", "early_logreg_gaze", "early_random_forest_all"} <= methods
    # Knowing the history must beat always guessing the most common action.
    assert summary.loc["markov2", "top1_mean"] > summary.loc["baseline", "top1_mean"]
    assert (summary["top3_mean"] >= summary["top1_mean"]).all()
    # Every scripted transition is found: a task with n steps has n - 1 transitions.
    per_participant = sum(len(steps) - 1 for steps in CONFIG["sequence_tasks"].values())
    assert len(outputs["transitions"]) == 3 * per_participant
    for name in ["unit_folds.csv", "unit_summary.csv", "unit_transitions.csv",
                 "unit_transitions.png", "unit_comparison.png"]:
        assert (tmp_path / name).exists(), name


def test_task_name_is_never_a_feature(synthetic_frames) -> None:
    from src.sequence.next_action import feature_matrix

    table = extract_transitions(synthetic_frames, CONFIG)
    X = feature_matrix(table, ["hand_", "face_", "gaze_"], STATES)
    assert not any(column.startswith("meta_") for column in X.columns)
    assert "next_action" not in X.columns and "prev_action" not in X.columns


def test_needs_two_participants(tmp_path: Path) -> None:
    frames = sequence_frames([["move", "left_click", "idle"]])
    with pytest.raises(ValueError, match="at least 2 participants"):
        run(frames, CONFIG, True, "x", True, tmp_path, tmp_path)

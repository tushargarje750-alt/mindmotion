"""Tests for Phase 6: modality subsets, late fusion, stacking, Wilcoxon, importance."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.modeling.importance import (
    feature_groups,
    grouped_permutation_importance,
    modality_shares,
    source_feature,
)
from src.modeling.modality_comparison import (
    aligned_probabilities,
    compare_all_vs_best_single,
    late_average,
    out_of_fold_probabilities,
    run,
    subset_columns,
)

CONFIG = load_config()
INTENTS = CONFIG["intents"]


def fake_windows(n_participants: int = 3, per_class: int = 10, seed: int = 0) -> pd.DataFrame:
    """Hand features separate all intents; face only separates some; gaze is pure noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_participants):
        for label, intent in enumerate(INTENTS):
            for _ in range(per_class):
                rows.append({
                    "meta_participant": f"P{p}", "meta_session_type": "trials",
                    "meta_intent": intent, "meta_target_zone": 4, "meta_synthetic": True,
                    "hand_pinch_index_mean": label + rng.normal(0, 0.2),
                    "hand_pinch_index_max": label + rng.normal(0, 0.2),
                    "face_yaw_mean": (label // 4) + rng.normal(0, 0.2),
                    "gaze_h_mean": rng.normal(0, 1),
                    "gaze_zone_mode": 4.0,
                })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Subsets and probabilities
# ----------------------------------------------------------------------


def test_subsets_are_selected_by_prefix() -> None:
    columns = ["hand_a", "hand_b", "face_c", "gaze_d"]
    assert subset_columns(columns, ["hand_"]) == ["hand_a", "hand_b"]
    assert subset_columns(columns, ["face_", "gaze_"]) == ["face_c", "gaze_d"]
    assert subset_columns(columns, ["hand_", "face_", "gaze_"]) == columns


def test_config_has_all_seven_subsets() -> None:
    assert list(CONFIG["modality"]["subsets"]) == [
        "hand", "face", "gaze", "hand+face", "hand+gaze", "face+gaze", "all",
    ]


def test_probabilities_are_aligned_to_label_order() -> None:
    probabilities = np.array([[0.7, 0.3]])
    aligned = aligned_probabilities(probabilities, np.array(["b", "a"]), ["a", "b", "c"])
    np.testing.assert_allclose(aligned, [[0.3, 0.7, 0.0]])


def test_late_average_lets_a_confident_modality_win() -> None:
    labels = ["click", "move"]
    hand = np.array([[0.9, 0.1]])   # sure it is a click
    face = np.array([[0.4, 0.6]])   # weakly prefers move
    gaze = np.array([[0.45, 0.55]])
    assert late_average([hand, face, gaze], labels).tolist() == ["click"]


def test_stacking_inputs_are_out_of_fold() -> None:
    """Every training window must be predicted by a model that never saw it.

    A 1-nearest-neighbour model would predict its own training windows
    perfectly; out-of-fold predictions on noise must look like chance instead.
    """
    rng = np.random.default_rng(0)
    n = 60
    X = pd.DataFrame({"hand_x": rng.normal(size=n)})
    y = np.array(["a", "b"] * (n // 2))
    groups = np.repeat(["P0", "P1", "P2"], n // 3)
    probabilities = out_of_fold_probabilities(
        "knn", {"clf__n_neighbors": 1}, X, y, groups, ["a", "b"], CONFIG
    )
    in_sample_accuracy = 1.0  # what 1-NN would get on its own training data
    oof_accuracy = (np.array(["a", "b"])[probabilities.argmax(axis=1)] == y).mean()
    assert oof_accuracy < in_sample_accuracy - 0.2


# ----------------------------------------------------------------------
# Wilcoxon comparison
# ----------------------------------------------------------------------


def make_folds(all_scores, hand_scores, face_scores) -> pd.DataFrame:
    rows = []
    for subset, scores in [("all", all_scores), ("hand", hand_scores), ("face", face_scores),
                           ("gaze", [0.1] * len(all_scores))]:
        for i, score in enumerate(scores):
            rows.append({"model": "rf", "subset": subset, "test_participant": f"P{i}",
                         "macro_f1": score, "false_click_rate": 1 - score})
    return pd.DataFrame(rows)


def test_wilcoxon_compares_all_with_the_best_single_modality() -> None:
    folds = make_folds([0.9, 0.92, 0.95, 0.91, 0.93, 0.94],
                       [0.8, 0.81, 0.85, 0.82, 0.80, 0.83],
                       [0.5, 0.52, 0.55, 0.51, 0.53, 0.54])
    result = compare_all_vs_best_single(folds, ["hand", "face", "gaze"]).iloc[0]
    assert result["best_single"] == "hand"
    assert result["mean_difference"] == pytest.approx(0.1067, abs=1e-3)
    assert result["p_value"] == pytest.approx(0.03125)          # all 6 differences positive
    assert result["smallest_possible_p"] == pytest.approx(2 / 2**6)


def test_with_five_participants_p_below_005_is_impossible() -> None:
    folds = make_folds([0.99] * 5, [0.5] * 5, [0.4] * 5)
    folds.loc[folds["subset"] == "all", "macro_f1"] += np.linspace(0, 0.004, 5)
    result = compare_all_vs_best_single(folds, ["hand", "face", "gaze"]).iloc[0]
    assert result["p_value"] >= 0.0625                          # huge effect, still "not significant"


def test_identical_scores_give_p_equal_one() -> None:
    folds = make_folds([0.8] * 4, [0.8] * 4, [0.5] * 4)
    assert compare_all_vs_best_single(folds, ["hand", "face", "gaze"]).iloc[0]["p_value"] == 1.0


def test_false_click_comparison_picks_the_lowest_rate() -> None:
    folds = make_folds([0.9] * 4, [0.8] * 4, [0.6] * 4)
    result = compare_all_vs_best_single(folds, ["hand", "face", "gaze"], "false_click_rate").iloc[0]
    assert result["best_single"] == "hand"                      # rate 0.2 beats face 0.4


# ----------------------------------------------------------------------
# Feature importance
# ----------------------------------------------------------------------


def test_window_columns_are_grouped_by_source_feature() -> None:
    sources = {"hand_pinch_index"}
    assert source_feature("hand_pinch_index_mean", sources) == "hand_pinch_index"
    assert source_feature("hand_pinch_index_delta", sources) == "hand_pinch_index"
    assert source_feature("hand_pinch_index_events", sources) == "hand_pinch_index_events"
    groups = feature_groups(["hand_pinch_index_mean", "hand_pinch_index_max", "gaze_dispersion"])
    assert groups["hand_pinch_index"] == ["hand_pinch_index_mean", "hand_pinch_index_max"]
    assert groups["gaze_dispersion"] == ["gaze_dispersion"]


class ThresholdModel:
    """Predicts 'b' when column 'hand_x' is positive: only that column matters."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.where(X["hand_x"] > 0, "b", "a")


def test_permutation_importance_finds_the_used_feature() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"hand_x": rng.normal(size=200), "face_noise": rng.normal(size=200)})
    y = np.where(X["hand_x"] > 0, "b", "a")
    drops = grouped_permutation_importance(
        ThresholdModel(), X, y, {"hand_x": ["hand_x"], "face_noise": ["face_noise"]}, 3, rng
    )
    assert np.mean(drops["hand_x"]) > 0.3
    assert np.mean(drops["face_noise"]) == pytest.approx(0.0)


def test_modality_shares_sum_to_one() -> None:
    table = pd.DataFrame({"modality": ["hand", "hand", "face", "gaze"], "v": [0.3, 0.3, 0.4, -0.1]})
    shares = modality_shares(table, "v")
    assert shares.sum() == pytest.approx(1.0)
    assert shares["gaze"] == 0.0                                # negative drop counts as zero


# ----------------------------------------------------------------------
# End to end
# ----------------------------------------------------------------------


def test_full_modality_run(tmp_path: Path) -> None:
    outputs = run(
        fake_windows(), CONFIG, ["dummy", "logreg", "random_forest"], quick=True, stacking=True,
        experiment="unit", synthetic=True, results_dir=tmp_path, figures_dir=tmp_path,
    )
    summary = outputs["summary"].set_index(["model", "subset"])
    subsets = set(outputs["summary"]["subset"])
    assert {"hand", "face", "gaze", "hand+face", "all", "late_avg", "late_stack"} <= subsets

    # The fake data is built so that hand features are informative and gaze is noise.
    rf = "random_forest"
    assert summary.loc[(rf, "hand"), "macro_f1_mean"] > summary.loc[(rf, "gaze"), "macro_f1_mean"] + 0.3
    # Importance should point at the hand.
    top = outputs["permutation_importance"].iloc[0]
    assert top["modality"] == "hand"
    by_modality = outputs["modality_importance"].set_index("feature")["f1_drop"]
    assert by_modality["hand"] > by_modality["gaze"]

    for name in ["unit_folds.csv", "unit_summary.csv", "unit_wilcoxon.csv",
                 "unit_rf_importance.csv", "unit_permutation_importance.csv",
                 "unit_modality_importance.csv",
                 "unit_heatmap.png", "unit_rf_importance.png", "unit_permutation_importance.png"]:
        assert (tmp_path / name).exists(), name


def test_whole_modality_shuffle_reveals_redundant_features() -> None:
    """Two copies of the same signal: shuffling one copy does nothing, shuffling the modality does."""
    from src.modeling.importance import modality_groups

    rng = np.random.default_rng(1)
    signal = rng.normal(size=300)
    X = pd.DataFrame({"hand_a": signal, "hand_b": signal, "face_n": rng.normal(size=300)})
    y = np.where(signal > 0, "b", "a")

    class EitherCopy:
        def predict(self, data):   # uses whichever copy agrees with the majority of the two
            return np.where((data["hand_a"] + data["hand_b"]) / 2 > 0, "b", "a")

    single = grouped_permutation_importance(EitherCopy(), X, y, {"hand_a": ["hand_a"]}, 3, rng)
    whole = grouped_permutation_importance(EitherCopy(), X, y, modality_groups(list(X.columns)), 3, rng)
    assert np.mean(whole["hand"]) > np.mean(single["hand_a"]) + 0.1
    assert np.mean(whole["face"]) == pytest.approx(0.0)

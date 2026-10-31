"""Tests for Phase 5: classifiers, metrics, and leave-one-participant-out.

Uses a tiny artificial window table (a few participants, easy classes),
so the whole LOPO loop runs in seconds.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.modeling.classifiers import (
    ALL_MODELS,
    TREE_MODELS,
    build_model,
    param_grid,
    quick_params,
    with_probabilities,
)
from src.modeling.evaluate import (
    confusion_counts,
    false_click_rate,
    fold_metrics,
    per_class_metrics,
    summarize,
)
from src.modeling.train import run_experiment, run_lopo, task_data, tune_and_fit

CONFIG = load_config()
FIXED = CONFIG["modeling"]["fixed"]
INTENTS = CONFIG["intents"]


def fake_windows(n_participants: int = 3, per_class: int = 12, seed: int = 0) -> pd.DataFrame:
    """Easy synthetic windows: each intent shifts a few features by a known amount."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_participants):
        offset = rng.normal(0, 0.2)                 # each person is a little different
        for label, intent in enumerate(INTENTS):
            for _ in range(per_class):
                row = {
                    "meta_participant": f"P{p}", "meta_session_type": "trials",
                    "meta_intent": intent, "meta_target_zone": label % 9 if intent != "idle" else -1,
                    "meta_synthetic": True,
                    "hand_a": label + offset + rng.normal(0, 0.3),
                    "face_b": (label % 3) + rng.normal(0, 0.3),
                    "gaze_c": rng.normal(0, 1),
                    "gaze_zone_mode": float(label % 9),
                }
                rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Classifiers
# ----------------------------------------------------------------------


@pytest.mark.parametrize("name", ALL_MODELS)
def test_every_model_builds_and_trains(name: str) -> None:
    X, y, _, _ = task_data(fake_windows(), "intent", CONFIG)
    model = build_model(name, 0, FIXED)
    model.set_params(**quick_params(param_grid(name, CONFIG["modeling"]["grids"])))
    model.fit(X, y)
    assert len(model.predict(X)) == len(X)
    has_scaler = "scale" in model.named_steps
    assert has_scaler == (name not in TREE_MODELS)


def test_grids_use_pipeline_names_and_tuples() -> None:
    grid = param_grid("mlp", CONFIG["modeling"]["grids"])
    assert all(key.startswith("clf__") for key in grid)
    assert all(isinstance(size, tuple) for size in grid["clf__hidden_layer_sizes"])
    assert param_grid("naive_bayes", CONFIG["modeling"]["grids"]) == {}


def test_final_svm_can_output_probabilities() -> None:
    X, y, _, _ = task_data(fake_windows(), "intent", CONFIG)
    model = with_probabilities(build_model("svm_rbf", 0, FIXED)).fit(X, y)
    probabilities = model.predict_proba(X.iloc[:5])
    assert probabilities.shape == (5, len(INTENTS))
    assert np.allclose(probabilities.sum(axis=1), 1.0)


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------


def test_false_click_rate() -> None:
    click, non_click = ["left_click", "right_click"], ["idle", "move", "confused", "scroll"]
    y_true = ["move", "move", "idle", "scroll", "left_click", "cancel"]
    y_pred = ["left_click", "move", "right_click", "scroll", "move", "left_click"]
    # 4 non-click windows (move, move, idle, scroll); 2 were predicted as clicks.
    assert false_click_rate(np.array(y_true), np.array(y_pred), click, non_click) == pytest.approx(0.5)
    assert np.isnan(false_click_rate(np.array(["drag"]), np.array(["drag"]), click, non_click))


def test_macro_f1_punishes_ignoring_a_rare_class() -> None:
    y_true = np.array(["a"] * 9 + ["b"])
    y_pred = np.array(["a"] * 10)                 # never predicts "b"
    metrics = fold_metrics(y_true, y_pred, None)
    assert metrics["accuracy"] == pytest.approx(0.9)
    assert metrics["macro_f1"] < 0.5              # accuracy looks good, macro F1 does not


def test_per_class_and_confusion() -> None:
    y_true, y_pred = np.array(["a", "a", "b"]), np.array(["a", "b", "b"])
    table = per_class_metrics(y_true, y_pred, ["a", "b"]).set_index("label")
    assert table.loc["a", "recall"] == pytest.approx(0.5)
    assert table.loc["b", "precision"] == pytest.approx(0.5)
    counts = confusion_counts(y_true, y_pred, ["a", "b"]).set_index(["true", "predicted"])["count"]
    assert counts[("a", "b")] == 1 and counts[("a", "a")] == 1 and counts[("b", "a")] == 0


def test_summary_mean_and_std() -> None:
    folds = pd.DataFrame({
        "model": ["m", "m"], "accuracy": [0.8, 1.0], "macro_f1": [0.6, 0.8],
        "false_click_rate": [0.1, 0.3], "inference_ms": [1.0, 3.0],
    })
    summary = summarize(folds)
    assert summary.loc["m", "macro_f1_mean"] == pytest.approx(0.7)
    assert summary.loc["m", "macro_f1_std"] == pytest.approx(0.1)


# ----------------------------------------------------------------------
# Leave-one-participant-out and leakage
# ----------------------------------------------------------------------


def test_lopo_tests_every_participant_once() -> None:
    X, y, groups, labels = task_data(fake_windows(), "intent", CONFIG)
    tables = run_lopo(X, y, groups, labels, ["dummy", "logreg"], CONFIG, quick=True,
                      false_click=CONFIG["modeling"]["false_click"])
    folds = tables["folds"]
    assert sorted(folds["test_participant"].unique()) == ["P0", "P1", "P2"]
    assert (folds.groupby("model").size() == 3).all()
    logreg = folds[folds["model"] == "logreg"]["macro_f1"].mean()
    dummy = folds[folds["model"] == "dummy"]["macro_f1"].mean()
    assert logreg > dummy + 0.3            # a real model must clearly beat the baseline


def test_tuning_never_sees_the_test_participant(monkeypatch) -> None:
    """Spy on GridSearchCV.fit: the participants it receives must exclude the test person."""
    from sklearn.model_selection import GridSearchCV

    seen_groups = []
    original_fit = GridSearchCV.fit

    def spy_fit(self, X, y=None, *, groups=None, **kwargs):
        seen_groups.append(set(groups))
        return original_fit(self, X, y, groups=groups, **kwargs)

    monkeypatch.setattr(GridSearchCV, "fit", spy_fit)
    X, y, groups, labels = task_data(fake_windows(n_participants=4), "intent", CONFIG)
    run_lopo(X, y, groups, labels, ["knn"], CONFIG, quick=False, false_click=None)

    assert len(seen_groups) == 4                          # one search per fold
    all_people = {"P0", "P1", "P2", "P3"}
    for fold_groups in seen_groups:
        assert len(fold_groups) == 3                      # the 3 training participants only
        assert fold_groups < all_people


def test_scaler_is_fitted_on_training_data_only() -> None:
    X, y, groups, _ = task_data(fake_windows(), "intent", CONFIG)
    train = groups != "P0"
    model, _ = tune_and_fit("logreg", X[train], y[train], groups[train], CONFIG, quick=True)
    scaler = model.named_steps["scale"]
    np.testing.assert_allclose(scaler.mean_, X[train].mean().to_numpy())


def test_gaze_zone_task_uses_only_gaze_features() -> None:
    X, y, _, labels = task_data(fake_windows(), "gaze_zone", CONFIG)
    assert all(column.startswith("gaze_") for column in X.columns)
    assert set(np.unique(y)) <= set(range(9))
    assert labels == sorted(labels)


def test_full_experiment_writes_results_figures_and_model(tmp_path: Path) -> None:
    summary = run_experiment(
        fake_windows(), "intent", CONFIG, ["dummy", "logreg", "random_forest"], quick=True,
        experiment="unit", synthetic=True,
        results_dir=tmp_path / "results", figures_dir=tmp_path / "figures", models_dir=tmp_path / "models",
    )
    assert {"dummy", "logreg", "random_forest"} == set(summary.index)
    for name in ["unit_folds.csv", "unit_summary.csv", "unit_per_class.csv", "unit_confusion.csv"]:
        assert (tmp_path / "results" / name).exists()
    assert (tmp_path / "figures" / "unit_model_comparison.png").exists()
    assert len(list((tmp_path / "figures").glob("unit_confusion_*.png"))) == 1

    bundle = joblib.load(tmp_path / "models" / "unit.joblib")
    assert bundle["model_name"] in {"logreg", "random_forest"}
    X, _, _, _ = task_data(fake_windows(), "intent", CONFIG)
    probabilities = bundle["model"].predict_proba(X[bundle["features"]].iloc[:3])
    assert probabilities.shape == (3, len(bundle["labels"]))


def test_gaze_zone_experiment_includes_calibration_baseline(tmp_path: Path) -> None:
    summary = run_experiment(
        fake_windows(), "gaze_zone", CONFIG, ["dummy", "logreg"], quick=True,
        experiment="unit_gaze", synthetic=True,
        results_dir=tmp_path, figures_dir=tmp_path, models_dir=tmp_path,
    )
    assert "calibration_only" in summary.index
    assert summary.loc["calibration_only", "accuracy_mean"] == pytest.approx(1.0)


def test_one_participant_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least 2 participants"):
        run_experiment(fake_windows(n_participants=1), "intent", CONFIG, ["dummy"], True,
                       "x", True, tmp_path, tmp_path, tmp_path)

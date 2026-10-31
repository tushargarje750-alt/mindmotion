"""Train and compare classifiers with leave-one-participant-out evaluation.

The most important idea in this file: split by PARTICIPANT
----------------------------------------------------------
Our windows overlap: a new 1-second window starts every ~1/6 second, so
neighbouring windows share most of their frames and are near-duplicates.
If we split windows randomly into train and test, almost every test
window has a twin in the training set. The model then looks excellent
because it is *recognizing windows it has basically already seen*, not
because it understands the gestures. Accuracy from a random split is
therefore inflated and says little about a NEW user.

**Leave-One-Participant-Out (LOPO):** train on all participants except
one, test on the left-out person, and repeat so every participant is
tested once. This answers the real question: "how well does the system
work for someone it has never seen?"

Nested tuning (no peeking at the test person)
---------------------------------------------
Hyperparameters (e.g. SVM's ``C``) are chosen with ``GridSearchCV`` using
ONLY the training participants, again split by participant
(``GroupKFold``). The test participant is never used for any choice:
not for scaling, not for tuning, not for picking settings. Otherwise
the reported score would be optimistically biased.

Two tasks
---------
* ``intent`` - 8 pointer intents from all hand, face and gaze features.
* ``gaze_zone`` - which of the 9 screen zones the user looks at, from
  gaze features only (eyes + head pose). It also reports the
  ``calibration_only`` baseline: the zone that the per-person calibration
  alone predicts, without any classifier.

Run::

    python -m src.modeling.train --synthetic --quick     # fast smoke test (no tuning)
    python -m src.modeling.train --synthetic             # full comparison
    python -m src.modeling.train --synthetic --task gaze_zone
    python -m src.modeling.train                         # real data
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut

from src.features.frame_features import MODALITY_PREFIXES
from src.modeling.classifiers import (
    ALL_MODELS,
    BASELINE_MODEL,
    build_model,
    param_grid,
    quick_params,
    with_probabilities,
)
from src.modeling.evaluate import (
    best_model,
    confusion_counts,
    fold_metrics,
    format_summary,
    make_figures,
    per_class_metrics,
    result_paths,
    summarize,
)

TASKS = ("intent", "gaze_zone")
CALIBRATION_BASELINE = "calibration_only"


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------


def feature_columns(table: pd.DataFrame, prefixes: tuple[str, ...] = MODALITY_PREFIXES) -> list[str]:
    """All feature columns starting with one of the given modality prefixes."""
    return [column for column in table.columns if column.startswith(prefixes)]


def task_data(
    windows: pd.DataFrame, task: str, config: dict[str, Any]
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list]:
    """Select rows, features and labels for a task.

    Returns (X, y, groups, labels): groups = participant of each window.
    """
    modeling = config["modeling"]
    if task == "intent":
        rows = windows
        if modeling["session_type"] != "all":
            rows = rows[rows["meta_session_type"] == modeling["session_type"]]
        features = feature_columns(rows)
        labels = [intent for intent in config["intents"] if intent in set(rows["meta_intent"])]
        y = rows["meta_intent"].to_numpy()
    elif task == "gaze_zone":
        rows = windows[
            (windows["meta_session_type"] == "trials")
            & windows["meta_intent"].isin(modeling["gaze_zone_intents"])
            & (windows["meta_target_zone"] >= 0)
        ]
        features = feature_columns(rows, ("gaze_",))
        labels = sorted(int(zone) for zone in rows["meta_target_zone"].unique())
        y = rows["meta_target_zone"].astype(int).to_numpy()
    else:
        raise ValueError(f"Unknown task {task}; choose from {TASKS}.")

    X = rows[features].astype(np.float64)
    groups = rows["meta_participant"].astype(str).to_numpy()
    return X, y, groups, labels


# ----------------------------------------------------------------------
# Tuning and fitting
# ----------------------------------------------------------------------


def tune_and_fit(
    name: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
    config: dict[str, Any], quick: bool, probability: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Choose hyperparameters with participant-wise CV on (X, y), then fit.

    Returns (fitted pipeline, chosen parameters).
    """
    modeling = config["modeling"]
    random_state = config["random_state"]
    pipeline = build_model(name, random_state, modeling["fixed"])
    grid = param_grid(name, modeling["grids"])
    n_splits = min(modeling["inner_cv_folds"], len(np.unique(groups)))

    if not grid:
        chosen: dict[str, Any] = {}
    elif quick or n_splits < 2:
        # --quick, or too few participants to tune: use the first grid value.
        chosen = quick_params(grid)
    else:
        search = GridSearchCV(
            pipeline, grid, cv=GroupKFold(n_splits=n_splits),
            scoring=modeling["scoring"], n_jobs=modeling["n_jobs"],
        )
        search.fit(X, y, groups=groups)
        chosen = search.best_params_

    final = build_model(name, random_state, modeling["fixed"])
    final.set_params(**chosen)
    if probability:
        final = with_probabilities(final)
    final.fit(X, y)
    return final, chosen


def time_per_window_ms(model: Any, X: pd.DataFrame, n_windows: int) -> float:
    """Average time to classify ONE window, as the live demo will do it."""
    sample = X.iloc[:n_windows]
    if len(sample) == 0:
        return float("nan")
    start = time.perf_counter()
    for index in range(len(sample)):
        model.predict(sample.iloc[index:index + 1])
    return (time.perf_counter() - start) * 1000 / len(sample)


# ----------------------------------------------------------------------
# Leave-one-participant-out
# ----------------------------------------------------------------------


def run_lopo(
    X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, labels: list,
    models: list[str], config: dict[str, Any], quick: bool,
    false_click: dict[str, list[str]] | None, calibration_baseline: bool = False,
) -> dict[str, pd.DataFrame]:
    """Evaluate every model with leave-one-participant-out.

    Returns tables: folds (one row per fold x model), per_class, confusion, params.
    """
    fold_rows, per_class_tables, confusion_tables, param_rows = [], [], [], []
    splitter = LeaveOneGroupOut()
    n_folds = splitter.get_n_splits(groups=groups)
    timing_windows = config["modeling"]["timing_windows"]

    for fold, (train_index, test_index) in enumerate(splitter.split(X, y, groups)):
        test_person = groups[test_index][0]
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y[train_index], y[test_index]
        scores = []

        predictions: dict[str, tuple[np.ndarray, float]] = {}
        if calibration_baseline:
            # The calibrated zone itself, no classifier involved.
            predictions[CALIBRATION_BASELINE] = (X_test["gaze_zone_mode"].astype(int).to_numpy(), 0.0)

        for name in models:
            model, chosen = tune_and_fit(name, X_train, y_train, groups[train_index], config, quick)
            predictions[name] = (model.predict(X_test), time_per_window_ms(model, X_test, timing_windows))
            param_rows.append({"fold": fold, "test_participant": test_person, "model": name,
                               "params": str(chosen)})

        for name, (y_pred, milliseconds) in predictions.items():
            metrics = fold_metrics(y_test, y_pred, false_click)
            fold_rows.append({"fold": fold, "test_participant": test_person, "model": name,
                              "n_test_windows": len(test_index), **metrics, "inference_ms": milliseconds})
            per_class_tables.append(per_class_metrics(y_test, y_pred, labels).assign(fold=fold, model=name))
            confusion_tables.append(confusion_counts(y_test, y_pred, labels).assign(fold=fold, model=name))
            scores.append(f"{name} {metrics['macro_f1']:.2f}")

        print(f"  fold {fold + 1}/{n_folds} (test = {test_person}): " + " | ".join(scores))

    return {
        "folds": pd.DataFrame(fold_rows),
        "per_class": pd.concat(per_class_tables, ignore_index=True),
        "confusion": pd.concat(confusion_tables, ignore_index=True),
        "params": pd.DataFrame(param_rows),
    }


# ----------------------------------------------------------------------
# One full experiment
# ----------------------------------------------------------------------


def save_final_model(
    name: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, labels: list,
    config: dict[str, Any], quick: bool, info: dict[str, Any], path: Path,
) -> Path:
    """Tune and train the best model on ALL participants and save it for the live demo.

    The LOPO scores above estimate how good this model is for a new user;
    the saved model itself is trained on everyone, because more data helps.
    It is made to output probabilities so the demo can show a confidence.
    """
    model, chosen = tune_and_fit(name, X, y, groups, config, quick, probability=True)
    bundle = {
        "model": model, "model_name": name, "params": chosen,
        "features": list(X.columns), "labels": labels,
        "participants": sorted(set(groups)), **info,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def run_experiment(
    windows: pd.DataFrame, task: str, config: dict[str, Any], models: list[str],
    quick: bool, experiment: str, synthetic: bool,
    results_dir: Path, figures_dir: Path, models_dir: Path,
) -> pd.DataFrame:
    """LOPO evaluation, result files, figures and the saved final model. Returns the summary."""
    X, y, groups, labels = task_data(windows, task, config)
    participants = sorted(set(groups))
    if len(participants) < 2:
        raise ValueError(
            f"Leave-one-participant-out needs at least 2 participants; found {participants}."
        )
    print(f"{experiment}: {len(X)} windows, {X.shape[1]} features, {len(labels)} classes, "
          f"{len(participants)} participants {'(quick: no tuning)' if quick else ''}")

    false_click = config["modeling"]["false_click"] if task == "intent" else None
    tables = run_lopo(X, y, groups, labels, models, config, quick, false_click,
                      calibration_baseline=(task == "gaze_zone"))
    tables["folds"]["synthetic"] = synthetic

    paths = result_paths(experiment, results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(tables["folds"])
    tables["folds"].to_csv(paths["folds"], index=False)
    tables["per_class"].to_csv(paths["per_class"], index=False)
    tables["confusion"].to_csv(paths["confusion"], index=False)
    tables["params"].to_csv(results_dir / f"{experiment}_params.csv", index=False)
    summary.to_csv(paths["summary"])

    figures = make_figures(experiment, summary, tables["confusion"], labels,
                           BASELINE_MODEL, figures_dir, synthetic)

    winner = best_model(summary, exclude={BASELINE_MODEL, CALIBRATION_BASELINE})
    model_path = save_final_model(
        winner, X, y, groups, labels, config, quick,
        {"task": task, "experiment": experiment, "synthetic": synthetic},
        models_dir / f"{experiment}.joblib",
    )

    print("\nMean +/- std over left-out participants (best macro F1 first):")
    print(format_summary(summary))
    print(f"\nBest model: {winner}. Trained on all participants and saved to {model_path}")
    print(f"Results: {paths['summary']}")
    for path in figures:
        print(f"Figure:  {path}")
    if synthetic:
        print("\nREMINDER: synthetic data. Near-perfect scores are expected and mean nothing;"
              " this run only shows that the pipeline works.")
    return summary


def main() -> int:
    from src.config import load_config, project_path

    parser = argparse.ArgumentParser(
        description="Compare classifiers with leave-one-participant-out evaluation."
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--synthetic", action="store_true", help="Use the synthetic window table.")
    parser.add_argument("--windows", default=None, help="Path to a window_features.parquet (overrides the default).")
    parser.add_argument("--task", choices=TASKS, default="intent", help="What to classify.")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=None,
                        help="Models to compare (default: modeling.models in config).")
    parser.add_argument("--quick", action="store_true",
                        help="Skip hyperparameter tuning (first grid values) for a fast test run.")
    parser.add_argument("--experiment", default=None, help="Name for result files (default: <task>_<synthetic|real>).")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = config["paths"]
    if args.windows:
        windows_path = Path(args.windows)
    elif args.synthetic:
        windows_path = project_path(config["synthetic"]["output_root"]) / "processed" / "window_features.parquet"
    else:
        windows_path = project_path(paths["processed_data"]) / "window_features.parquet"
    if not windows_path.exists():
        print(f"Window table not found: {windows_path}")
        print("Build it first:  python -m src.dataset.build_dataset" + (" --synthetic" if args.synthetic else ""))
        return 1

    windows = pd.read_parquet(windows_path)
    synthetic = bool(windows["meta_synthetic"].any())
    experiment = args.experiment or f"{args.task}_{'synthetic' if synthetic else 'real'}"
    models = args.models or config["modeling"]["models"]

    started = time.perf_counter()
    try:
        run_experiment(
            windows, args.task, config, models, args.quick, experiment, synthetic,
            project_path(paths["results"]), project_path(paths["figures"]),
            project_path(paths["trained_models"]),
        )
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    print(f"Finished in {time.perf_counter() - started:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

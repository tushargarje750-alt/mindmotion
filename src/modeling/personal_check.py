"""How good is a model for ONE person? (works with a single participant)

Leave-one-participant-out needs at least 2 people. Before that, this
check answers a narrower question: "does the model recognize this
person's intents in trials it has never seen?"

It splits by TRIAL, never by window: all windows of one trial go to the
same side, because overlapping windows from the same trial are
near-duplicates (the same leakage problem as in Phase 5, one level down).

How to read the result
----------------------
* High here, but the live demo feels worse -> the model is fine; live
  behaviour differs from the recordings (different speed, posture,
  lighting, or gestures done differently than when prompted).
* Low here too -> the problem is in the data itself: look at the
  confusion list to see WHICH intents get mixed up, and record those
  gestures more distinctly.

This is NOT the result for the report: a personal score says nothing
about new users. Use src.modeling.train once 2+ participants exist.

Run::

    python -m src.modeling.personal_check --participant P01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

from src.modeling.evaluate import confusion_counts, false_click_rate, per_class_metrics, plot_confusion
from src.modeling.modality_comparison import subset_columns
from src.modeling.train import task_data, tune_and_fit


def personal_predictions(
    windows: pd.DataFrame, participant: str, config: dict[str, Any],
    model_name: str, prefixes: list[str], n_splits: int,
) -> tuple[np.ndarray, np.ndarray, list]:
    """Out-of-trial predictions for every window of one participant."""
    person = windows[windows["meta_participant"] == participant]
    if person.empty:
        raise ValueError(f"No windows for participant {participant}.")
    X, y, _, labels = task_data(person, "intent", config)
    X = X[subset_columns(list(X.columns), prefixes)]
    rows = person.loc[X.index]
    trial_groups = (rows["meta_session"].astype(str) + "_" + rows["meta_trial"].astype(str)).to_numpy()
    n_splits = min(n_splits, len(np.unique(trial_groups)))
    if n_splits < 2:
        raise ValueError("Need at least 2 trials.")

    predicted = np.empty(len(y), dtype=object)
    for train, test in GroupKFold(n_splits=n_splits).split(X, y, trial_groups):
        model, _ = tune_and_fit(model_name, X.iloc[train], y[train], trial_groups[train], config, quick=True)
        predicted[test] = model.predict(X.iloc[test])
    return y, predicted.astype(str), labels


def top_confusions(y_true: np.ndarray, y_pred: np.ndarray, n: int = 5) -> list[tuple[str, str, float]]:
    """The most frequent (true -> predicted) mistakes, as a share of the true class."""
    totals = pd.Series(y_true).value_counts()
    mistakes = pd.Series([(t, p) for t, p in zip(y_true, y_pred) if t != p]).value_counts()
    return [(t, p, count / totals[t]) for (t, p), count in mistakes.head(n).items()]


def main() -> int:
    from src.config import load_config, project_path

    parser = argparse.ArgumentParser(description="Within-person check: train on some trials, test on unseen trials.")
    parser.add_argument("--participant", required=True, help="Participant id, e.g. P01.")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--model", default=None, help="Classifier (default: demo.model).")
    parser.add_argument("--modality", choices=["all", "hand", "face", "gaze"], default="all")
    parser.add_argument("--folds", type=int, default=5, help="Number of trial groups (default 5).")
    parser.add_argument("--synthetic", action="store_true", help="Use the synthetic window table.")
    args = parser.parse_args()

    config = load_config(args.config)
    folder = (project_path(config["synthetic"]["output_root"]) / "processed") if args.synthetic \
        else project_path(config["paths"]["processed_data"])
    path = folder / "window_features.parquet"
    if not path.exists():
        print(f"Window table not found: {path}. Run src.dataset.build_dataset first.")
        return 1
    windows = pd.read_parquet(path)
    model_name = args.model or config["demo"]["model"]
    prefixes = config["modality"]["subsets"][args.modality]

    try:
        y, predicted, labels = personal_predictions(
            windows, args.participant, config, model_name, prefixes, args.folds)
    except ValueError as error:
        print(f"Error: {error}")
        return 1

    false_click = config["modeling"]["false_click"]
    print(f"{args.participant}, {model_name}, {args.modality} features, {len(y)} windows, "
          f"tested on trials the model never saw ({args.folds} groups of trials):\n")
    print(f"  accuracy          {accuracy_score(y, predicted):.2f}")
    print(f"  macro F1          {f1_score(y, predicted, average='macro', zero_division=0):.2f}")
    print(f"  false-click rate  {false_click_rate(y, predicted, false_click['click_intents'], false_click['non_click_intents']):.2f}")

    table = per_class_metrics(y, predicted, labels).set_index("label")
    print("\nPer intent (recall = how often this intent was recognized):")
    for label, row in table.iterrows():
        flag = "   <- weak" if row["recall"] < 0.6 else ""
        print(f"  {label:12s} recall {row['recall']:.2f}   precision {row['precision']:.2f}{flag}")

    print("\nMost common mistakes (true -> predicted, share of the true intent):")
    for true, pred, share in top_confusions(y, predicted):
        print(f"  {true:12s} -> {pred:12s} {share:.0%}")

    figure = plot_confusion(confusion_counts(y, predicted, labels), labels,
                            f"{args.participant}: unseen trials, {model_name} ({args.modality})",
                            project_path(config["paths"]["figures"]) / f"personal_{args.participant}_{args.modality}.png")
    print(f"\nFigure: {figure}")
    print("Note: a within-person score, not the result for new users (that needs 2+ participants).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Which modalities matter? Hand vs face vs gaze, alone and combined.

The research question
---------------------
Does combining hand, face and gaze recognize pointer intent better than
any single modality, and does it reduce false clicks (the Midas-touch
problem: looking or pointing at something is not the same as wanting to
click it)?

Two ways to combine modalities
------------------------------
* **Early fusion** - put the features of several modalities side by side
  and train ONE classifier on all of them (subsets ``hand+face``, ...,
  ``all``). The classifier can learn interactions such as "pinch AND eyes
  fixed on the target".
* **Late fusion** - train one classifier PER modality, then combine their
  outputs (class probabilities):

  * ``late_avg``   - average the three probability vectors. Simple, no
    extra training, and robust if one modality is weak.
  * ``late_stack`` - *stacking*: a small meta-classifier (logistic
    regression) learns how much to trust each modality. It must be
    trained on **out-of-fold** probabilities: predictions each base model
    made for training windows it had NOT been trained on. If we trained
    the meta-classifier on the base models' predictions for their own
    training data, those predictions would be overconfident, and the
    meta-classifier would learn to trust them too much.

Everything uses the same leave-one-participant-out protocol as Phase 5,
with tuning inside the training participants only.

Is the difference real?
-----------------------
For every model we compare ``all`` with the best single modality using a
**Wilcoxon signed-rank test** over the left-out participants: a paired
test (same person, two systems) that does not assume normally
distributed scores. Honest caveat: with only a handful of participants
the test has very little power. With n participants the smallest
possible two-sided p-value is 2 / 2^n, so with 5 participants it is
0.0625 - a "significant" p < 0.05 is IMPOSSIBLE, however large the
improvement. Report effect sizes (the F1 difference) alongside p-values.

Run::

    python -m src.modeling.modality_comparison --synthetic --quick   # no tuning, a few minutes
    python -m src.modeling.modality_comparison --synthetic           # with tuning (slow)
    python -m src.modeling.modality_comparison                       # real data
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict  # noqa: E402

from src.modeling.classifiers import BASELINE_MODEL, build_model, with_probabilities  # noqa: E402
from src.modeling.evaluate import fold_metrics  # noqa: E402
from src.modeling.importance import run_importance  # noqa: E402
from src.modeling.train import task_data, tune_and_fit  # noqa: E402

LATE_AVERAGE, LATE_STACK = "late_avg", "late_stack"
STAT_COLUMNS = ["macro_f1", "false_click_rate", "accuracy"]


# ----------------------------------------------------------------------
# Feature subsets and probabilities
# ----------------------------------------------------------------------


def subset_columns(columns: list[str], prefixes: list[str]) -> list[str]:
    """Columns belonging to the given modalities (selected only by name prefix)."""
    return [column for column in columns if column.startswith(tuple(prefixes))]


def aligned_probabilities(probabilities: np.ndarray, classes: np.ndarray, labels: list) -> np.ndarray:
    """Re-order probability columns to ``labels`` (a class a model never saw gets 0)."""
    aligned = np.zeros((len(probabilities), len(labels)))
    position = {label: index for index, label in enumerate(labels)}
    for column, label in enumerate(classes):
        aligned[:, position[label]] = probabilities[:, column]
    return aligned


def predict_probabilities(model: Any, X: pd.DataFrame, labels: list) -> np.ndarray:
    classifier = model.named_steps["clf"]
    return aligned_probabilities(model.predict_proba(X), classifier.classes_, labels)


def late_average(per_modality: list[np.ndarray], labels: list) -> np.ndarray:
    """Average the modalities' probabilities; predict the most probable class."""
    mean = np.mean(per_modality, axis=0)
    return np.asarray(labels)[mean.argmax(axis=1)]


# ----------------------------------------------------------------------
# Stacking
# ----------------------------------------------------------------------


def out_of_fold_probabilities(
    name: str, chosen: dict[str, Any], X: pd.DataFrame, y: np.ndarray,
    groups: np.ndarray, labels: list, config: dict[str, Any],
) -> np.ndarray:
    """Probabilities for every training window from a model that did NOT train on it.

    The training participants are split again by person (GroupKFold);
    each part is predicted by a model trained on the other parts.
    """
    model = build_model(name, config["random_state"], config["modeling"]["fixed"])
    model.set_params(**chosen)
    model = with_probabilities(model)
    n_splits = min(config["modeling"]["inner_cv_folds"], len(np.unique(groups)))
    probabilities = cross_val_predict(
        model, X, y, groups=groups, cv=GroupKFold(n_splits=n_splits), method="predict_proba"
    )
    # cross_val_predict orders columns by the sorted class names in y.
    return aligned_probabilities(probabilities, np.unique(y), labels)


def fit_stacker(oof_parts: list[np.ndarray], y: np.ndarray, C: float, random_state: int) -> LogisticRegression:
    """Meta-classifier: input = the modalities' probabilities side by side."""
    meta = LogisticRegression(C=C, max_iter=2000, random_state=random_state)
    meta.fit(np.hstack(oof_parts), y)
    return meta


# ----------------------------------------------------------------------
# The leave-one-participant-out loop over subsets
# ----------------------------------------------------------------------


def run_modality_lopo(
    X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, labels: list,
    models: list[str], config: dict[str, Any], quick: bool, stacking: bool,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate every subset x model with LOPO, plus late fusion.

    Returns (fold results, models trained on the ``all`` subset per fold
    for feature importance: {(fold, model): (fitted model, test index)}).
    """
    modality = config["modality"]
    subsets = modality["subsets"]
    singles = modality["late_fusion_modalities"]
    false_click = config["modeling"]["false_click"]
    rows, kept = [], {}
    n_folds = len(np.unique(groups))

    for fold, (train, test) in enumerate(LeaveOneGroupOut().split(X, y, groups)):
        person = groups[test][0]
        y_train, y_test, g_train = y[train], y[test], groups[train]
        print(f"  fold {fold + 1}/{n_folds} (test = {person})")
        probabilities: dict[tuple[str, str], np.ndarray] = {}   # (modality, model) -> test probs
        chosen_params: dict[tuple[str, str], dict] = {}

        for subset, prefixes in subsets.items():
            columns = subset_columns(list(X.columns), prefixes)
            X_sub = X[columns]
            need_probabilities = subset in singles
            scores = []
            for name in models:
                model, chosen = tune_and_fit(
                    name, X_sub.iloc[train], y_train, g_train, config, quick,
                    probability=need_probabilities,
                )
                y_pred = model.predict(X_sub.iloc[test])
                rows.append({"fold": fold, "test_participant": person, "subset": subset,
                             "model": name, **fold_metrics(y_test, y_pred, false_click)})
                scores.append(f"{name} {rows[-1]['macro_f1']:.2f}")
                if need_probabilities:
                    probabilities[(subset, name)] = predict_probabilities(model, X_sub.iloc[test], labels)
                    chosen_params[(subset, name)] = chosen
                if subset == "all":
                    kept[(fold, name)] = (model, test)
            print(f"    {subset:10s} " + " | ".join(scores))

        for name in models:
            if name == BASELINE_MODEL:
                continue
            parts = [probabilities[(single, name)] for single in singles]
            y_pred = late_average(parts, labels)
            rows.append({"fold": fold, "test_participant": person, "subset": LATE_AVERAGE,
                         "model": name, **fold_metrics(y_test, y_pred, false_click)})

            if stacking:
                oof = [
                    out_of_fold_probabilities(
                        name, chosen_params[(single, name)],
                        X[subset_columns(list(X.columns), subsets[single])].iloc[train],
                        y_train, g_train, labels, config,
                    )
                    for single in singles
                ]
                meta = fit_stacker(oof, y_train, modality["stacking_meta_C"], config["random_state"])
                y_pred = meta.predict(np.hstack(parts))
                rows.append({"fold": fold, "test_participant": person, "subset": LATE_STACK,
                             "model": name, **fold_metrics(y_test, y_pred, false_click)})

    return pd.DataFrame(rows), kept


# ----------------------------------------------------------------------
# Summaries, statistics and figures
# ----------------------------------------------------------------------


def subset_order(config: dict[str, Any], stacking: bool) -> list[str]:
    order = list(config["modality"]["subsets"]) + [LATE_AVERAGE]
    return order + [LATE_STACK] if stacking else order


def summary_table(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over folds for every (model, subset)."""
    grouped = folds.groupby(["model", "subset"])[STAT_COLUMNS]
    return grouped.mean().add_suffix("_mean").join(grouped.std(ddof=0).add_suffix("_std")).reset_index()


def compare_all_vs_best_single(
    folds: pd.DataFrame, singles: list[str], metric: str = "macro_f1"
) -> pd.DataFrame:
    """Paired Wilcoxon test: ``all`` vs each model's best single modality.

    For each model, the best single modality is the one with the highest
    mean of ``metric`` (lowest, for the false-click rate). The test pairs
    the two systems' scores on the same left-out participants.
    """
    lower_is_better = metric == "false_click_rate"
    rows = []
    for name, part in folds.groupby("model"):
        if name == BASELINE_MODEL:
            continue
        table = part.pivot_table(index="test_participant", columns="subset", values=metric)
        if "all" not in table or not set(singles) <= set(table.columns):
            continue
        means = table[singles].mean()
        best = means.idxmin() if lower_is_better else means.idxmax()
        paired = table[["all", best]].dropna()
        difference = paired["all"] - paired[best]
        n = len(paired)
        if n < 2 or np.allclose(difference, 0):
            p_value = 1.0   # identical scores: no evidence of any difference
        else:
            p_value = float(wilcoxon(paired["all"], paired[best]).pvalue)
        rows.append({
            "model": name, "metric": metric, "best_single": best,
            "all_mean": paired["all"].mean(), "best_single_mean": paired[best].mean(),
            "mean_difference": difference.mean(), "n_participants": n,
            "p_value": p_value, "smallest_possible_p": 2 / 2**n if n > 0 else float("nan"),
        })
    return pd.DataFrame(rows)


def plot_heatmaps(summary: pd.DataFrame, order: list[str], title: str, path: Path) -> Path:
    """Two heatmaps: macro F1 and false-click rate (rows = models, columns = subsets)."""
    figure, axes = plt.subplots(1, 2, figsize=(2.0 * len(order) + 4, 0.55 * summary["model"].nunique() + 2.5))
    panels = [("macro_f1_mean", "macro F1 (higher is better)", "Blues"),
              ("false_click_rate_mean", "false-click rate (lower is better)", "Reds")]
    columns = [s for s in order if s in set(summary["subset"])]
    # One row order for BOTH panels (best mean F1 first), so rows line up side by side.
    rows = summary.groupby("model")["macro_f1_mean"].mean().sort_values(ascending=False).index
    for axis, (column, label, colors) in zip(axes, panels):
        table = summary.pivot(index="model", columns="subset", values=column)
        table = table.reindex(index=rows, columns=columns)
        sns.heatmap(table, annot=True, fmt=".2f", cmap=colors, vmin=0,
                    vmax=1 if column == "macro_f1_mean" else max(0.05, float(np.nanmax(table.values))),
                    cbar_kws={"label": label}, ax=axis)
        axis.set_xlabel("features (early fusion)  |  late fusion")
        axis.set_ylabel("")
        axis.tick_params(axis="y", labelrotation=0)
        axis.tick_params(axis="x", labelrotation=35)
        axis.axvline(len(columns) - (2 if LATE_STACK in columns else 1), color="black", linewidth=2)
    figure.suptitle(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def print_overview(summary: pd.DataFrame, order: list[str]) -> None:
    for column, label in [("macro_f1_mean", "Macro F1"), ("false_click_rate_mean", "False-click rate")]:
        table = summary.pivot(index="model", columns="subset", values=column)
        table = table.reindex(columns=[s for s in order if s in table.columns])
        print(f"\n{label} (mean over left-out participants):")
        print(table.round(3).to_string())


def print_tests(tests: pd.DataFrame) -> None:
    print("\nAll modalities vs best single modality (paired Wilcoxon over participants):")
    if tests.empty:
        print("  (not enough data)")
        return
    for metric in ("macro_f1", "false_click_rate"):
        part = tests[tests["metric"] == metric]
        print(f"  {metric}:")
        for _, row in part.iterrows():
            print(f"    {row['model']:14s} all {row['all_mean']:.3f} vs {row['best_single']:5s} "
                  f"{row['best_single_mean']:.3f}  diff {row['mean_difference']:+.3f}  "
                  f"p = {row['p_value']:.3f}")
    n = int(tests["n_participants"].max())
    print(f"  Note: with {n} participants the smallest possible p-value is {2 / 2**n:.4f}. "
          "Report the differences, not only p.")


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------


def run(
    windows: pd.DataFrame, config: dict[str, Any], models: list[str], quick: bool,
    stacking: bool, experiment: str, synthetic: bool,
    results_dir: Path, figures_dir: Path, importance: bool = True,
) -> dict[str, pd.DataFrame]:
    X, y, groups, labels = task_data(windows, "intent", config)
    if len(set(groups)) < 2:
        raise ValueError("Leave-one-participant-out needs at least 2 participants.")
    order = subset_order(config, stacking)
    print(f"{experiment}: {len(X)} windows, {len(set(groups))} participants, "
          f"{len(models)} models x {len(order)} feature sets {'(quick: no tuning)' if quick else ''}")

    folds, kept = run_modality_lopo(X, y, groups, labels, models, config, quick, stacking)
    folds["synthetic"] = synthetic
    summary = summary_table(folds)
    singles = config["modality"]["late_fusion_modalities"]
    tests = pd.concat([compare_all_vs_best_single(folds, singles, metric)
                       for metric in ("macro_f1", "false_click_rate")], ignore_index=True)

    results_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(results_dir / f"{experiment}_folds.csv", index=False)
    summary.to_csv(results_dir / f"{experiment}_summary.csv", index=False)
    tests.to_csv(results_dir / f"{experiment}_wilcoxon.csv", index=False)
    note = " (SYNTHETIC - not real results)" if synthetic else ""
    heatmap = plot_heatmaps(summary, order, f"{experiment}: modality comparison{note}",
                            figures_dir / f"{experiment}_heatmap.png")

    print_overview(summary, order)
    print_tests(tests)
    print(f"\nResults: {results_dir / (experiment + '_summary.csv')}")
    print(f"Figure:  {heatmap}")

    outputs = {"folds": folds, "summary": summary, "tests": tests}
    if importance:
        outputs.update(run_importance(
            X, y, groups, kept, summary, config, experiment, synthetic, results_dir, figures_dir
        ))
    return outputs


def main() -> int:
    from src.config import load_config, project_path
    from src.modeling.classifiers import ALL_MODELS

    parser = argparse.ArgumentParser(description="Compare hand / face / gaze features, alone and fused.")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--synthetic", action="store_true", help="Use the synthetic window table.")
    parser.add_argument("--windows", default=None, help="Path to a window_features.parquet.")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=None,
                        help="Models to compare (default: modeling.models in config).")
    parser.add_argument("--quick", action="store_true", help="Skip hyperparameter tuning (much faster).")
    parser.add_argument("--no-stacking", action="store_true", help="Skip the stacking meta-classifier.")
    parser.add_argument("--no-importance", action="store_true", help="Skip feature importance.")
    parser.add_argument("--experiment", default=None, help="Name for result files (default: modality_<synthetic|real>).")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.windows:
        path = Path(args.windows)
    elif args.synthetic:
        path = project_path(config["synthetic"]["output_root"]) / "processed" / "window_features.parquet"
    else:
        path = project_path(config["paths"]["processed_data"]) / "window_features.parquet"
    if not path.exists():
        print(f"Window table not found: {path}")
        print("Build it first:  python -m src.dataset.build_dataset" + (" --synthetic" if args.synthetic else ""))
        return 1

    windows = pd.read_parquet(path)
    synthetic = bool(windows["meta_synthetic"].any())
    experiment = args.experiment or f"modality_{'synthetic' if synthetic else 'real'}"
    stacking = config["modality"]["stacking"] and not args.no_stacking
    started = time.perf_counter()
    try:
        run(windows, config, args.models or config["modeling"]["models"], args.quick, stacking,
            experiment, synthetic, project_path(config["paths"]["results"]),
            project_path(config["paths"]["figures"]), importance=not args.no_importance)
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    if synthetic:
        print("\nREMINDER: synthetic data - these numbers only show that the pipeline works.")
    print(f"Finished in {time.perf_counter() - started:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

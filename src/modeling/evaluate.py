"""Metrics, result tables and figures for classifier experiments.

The metrics and why we use them
-------------------------------
* **Accuracy** - fraction of windows classified correctly. Easy to read,
  but misleading when classes are unbalanced (always guessing the biggest
  class can look good).
* **Macro F1 (primary metric)** - for each class, F1 combines *precision*
  (of the windows predicted as this class, how many really were?) and
  *recall* (of the windows that really were this class, how many did we
  find?). Macro F1 averages F1 over classes with equal weight, so a model
  must do well on EVERY intent, not just the common ones.
* **Confusion matrix** - rows = true intent, columns = predicted intent.
  Normalized by row, the diagonal is each class's recall and the
  off-diagonal cells show WHICH intents get confused with each other.
* **False-click rate** - of all windows where the user did NOT want to
  click (idle, move, confused, scroll), the fraction predicted as a click.
  This is the "Midas touch" problem: a pointer that clicks whenever you
  look or point at something is unusable, even if overall accuracy is high.
* **Inference time** - milliseconds to classify one window. A live
  system gets a new window ~6 times per second, so this must stay small.

Every number is computed separately for each left-out participant (fold)
and reported as mean +/- standard deviation across folds. The standard
deviation shows how much performance varies from person to person.

Re-draw all figures from saved results::

    python -m src.modeling.evaluate --experiment intent_synthetic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

METRIC_COLUMNS = ["accuracy", "macro_f1", "false_click_rate", "inference_ms"]


# ----------------------------------------------------------------------
# Metrics for one fold
# ----------------------------------------------------------------------


def false_click_rate(
    y_true: np.ndarray, y_pred: np.ndarray, click: list[str], non_click: list[str]
) -> float:
    """Fraction of non-click windows that were predicted as a click (NaN if none)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    non_click_rows = np.isin(y_true, non_click)
    if not non_click_rows.any():
        return float("nan")
    return float(np.isin(y_pred[non_click_rows], click).mean())


def fold_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, false_click: dict[str, list[str]] | None
) -> dict[str, float]:
    """Accuracy, macro F1 and (for the intent task) false-click rate of one fold."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "false_click_rate": float("nan"),
    }
    if false_click is not None:
        metrics["false_click_rate"] = false_click_rate(
            y_true, y_pred, false_click["click_intents"], false_click["non_click_intents"]
        )
    return metrics


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list) -> pd.DataFrame:
    """Precision, recall, F1 and support (number of true windows) for each class."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return pd.DataFrame(
        {"label": labels, "precision": precision, "recall": recall, "f1": f1, "support": support}
    )


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, labels: list) -> pd.DataFrame:
    """Confusion matrix as a long table (true, predicted, count), easy to sum over folds."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    rows = [
        {"true": labels[i], "predicted": labels[j], "count": int(matrix[i, j])}
        for i in range(len(labels)) for j in range(len(labels))
    ]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Summaries over folds
# ----------------------------------------------------------------------


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of every metric per model, best macro F1 first."""
    grouped = folds.groupby("model")[METRIC_COLUMNS]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=0).add_suffix("_std"))
    summary["n_folds"] = folds.groupby("model").size()
    return summary.sort_values("macro_f1_mean", ascending=False)


def format_summary(summary: pd.DataFrame) -> str:
    """Readable table: 'mean +/- std' per metric."""
    table = pd.DataFrame(index=summary.index)
    for metric in METRIC_COLUMNS:
        mean, std = summary[f"{metric}_mean"], summary[f"{metric}_std"]
        if mean.isna().all():
            continue
        digits = 1 if metric == "inference_ms" else 3
        table[metric] = [
            "-" if np.isnan(m) else f"{m:.{digits}f} +/- {s:.{digits}f}" for m, s in zip(mean, std)
        ]
    return table.to_string()


def best_model(summary: pd.DataFrame, exclude: set[str]) -> str:
    """Model with the highest mean macro F1 (ignoring baselines)."""
    candidates = summary[~summary.index.isin(exclude)]
    return str(candidates["macro_f1_mean"].idxmax())


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------


def plot_model_comparison(summary: pd.DataFrame, baseline: str, title: str, path: Path) -> Path:
    """Bar chart of macro F1 (+ false-click rate when available), with error bars = std over folds."""
    has_false_clicks = not summary["false_click_rate_mean"].isna().all()
    panels = 2 if has_false_clicks else 1
    figure, axes = plt.subplots(1, panels, figsize=(6 * panels, 4.5), squeeze=False)
    order = summary.index.tolist()

    axis = axes[0, 0]
    colors = ["#999999" if name == baseline else "#3b6ea8" for name in order]
    axis.barh(order, summary["macro_f1_mean"], xerr=summary["macro_f1_std"], color=colors, capsize=3)
    if baseline in summary.index:
        axis.axvline(summary.loc[baseline, "macro_f1_mean"], color="#999999", linestyle="--", linewidth=1)
    axis.set_xlim(0, 1)
    axis.set_xlabel("macro F1 (higher is better)")
    axis.invert_yaxis()

    if has_false_clicks:
        axis = axes[0, 1]
        axis.barh(order, summary["false_click_rate_mean"], xerr=summary["false_click_rate_std"],
                  color="#c0504d", capsize=3)
        axis.set_xlim(0, max(0.05, float(summary["false_click_rate_mean"].max()) * 1.3))
        axis.set_xlabel("false-click rate (lower is better)")
        axis.invert_yaxis()
        axis.set_yticklabels([])

    figure.suptitle(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def plot_confusion(counts: pd.DataFrame, labels: list, title: str, path: Path) -> Path:
    """Row-normalized confusion matrix: each row shows where one TRUE class's windows went."""
    matrix = counts.pivot_table(index="true", columns="predicted", values="count", aggfunc="sum")
    matrix = matrix.reindex(index=labels, columns=labels).fillna(0)
    row_totals = matrix.sum(axis=1).replace(0, 1)
    normalized = matrix.div(row_totals, axis=0)

    size = max(5, 0.7 * len(labels) + 2)
    figure, axis = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(normalized, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                cbar_kws={"label": "fraction of true class"}, ax=axis)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.tick_params(axis="y", labelrotation=0)   # horizontal labels never overlap
    axis.set_title(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


# ----------------------------------------------------------------------
# Saving and re-plotting
# ----------------------------------------------------------------------


def result_paths(experiment: str, results_dir: Path) -> dict[str, Path]:
    return {
        "folds": results_dir / f"{experiment}_folds.csv",
        "summary": results_dir / f"{experiment}_summary.csv",
        "per_class": results_dir / f"{experiment}_per_class.csv",
        "confusion": results_dir / f"{experiment}_confusion.csv",
    }


def make_figures(
    experiment: str, summary: pd.DataFrame, confusion: pd.DataFrame, labels: list,
    baseline: str, figures_dir: Path, synthetic: bool,
) -> list[Path]:
    """Model comparison chart + confusion matrix of the best model."""
    note = " (SYNTHETIC data - not real results)" if synthetic else ""
    paths = [plot_model_comparison(
        summary, baseline, f"{experiment}: leave-one-participant-out{note}",
        figures_dir / f"{experiment}_model_comparison.png",
    )]
    winner = best_model(summary, exclude={baseline, "calibration_only"})
    winner_counts = confusion[confusion["model"] == winner]
    paths.append(plot_confusion(
        winner_counts, labels, f"{experiment}: {winner}, all folds{note}",
        figures_dir / f"{experiment}_confusion_{winner}.png",
    ))
    return paths


def main() -> int:
    from src.config import load_config, project_path

    parser = argparse.ArgumentParser(description="Re-draw figures and print the summary of a saved experiment.")
    parser.add_argument("--experiment", required=True, help="Experiment name, e.g. intent_synthetic.")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = result_paths(args.experiment, project_path(config["paths"]["results"]))
    if not paths["folds"].exists():
        print(f"No saved results for '{args.experiment}' ({paths['folds']}). Run src.modeling.train first.")
        return 1
    folds = pd.read_csv(paths["folds"])
    confusion = pd.read_csv(paths["confusion"])
    summary = summarize(folds)
    labels = list(dict.fromkeys(confusion["true"].tolist()))
    synthetic = bool(folds["synthetic"].iloc[0]) if "synthetic" in folds else False
    figures = make_figures(args.experiment, summary, confusion, labels, "dummy",
                           project_path(config["paths"]["figures"]), synthetic)
    print(format_summary(summary))
    for path in figures:
        print(f"Figure: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

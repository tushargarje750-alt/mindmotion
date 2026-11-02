"""Which features does the classifier actually rely on?

Two complementary measures
--------------------------
1. **Random forest importance** (also called *impurity* or *Gini*
   importance): how much each feature's splits purify the classes inside
   the forest's trees, averaged over trees. Free to compute, but it has
   known biases: it favours features with many distinct values, and it is
   measured on the TRAINING data.

2. **Permutation importance** on the best model, measured on the
   LEFT-OUT participant: shuffle a feature's values across windows
   (destroying its link to the label but keeping its distribution) and
   measure how much macro F1 drops. A big drop = the model needed that
   feature for new people. It works for any model.

Why permute GROUPS of columns
-----------------------------
Each per-frame feature appears five times in a window (mean, std, min,
max, delta), and these copies are strongly correlated. Shuffling only the
``_mean`` column would barely hurt, because the model can fall back on
the ``_min``/``_max`` copies, so every copy would look unimportant.
We therefore shuffle all columns derived from the same per-frame
feature together (e.g. every ``hand_pinch_index_*`` statistic) and
report importance per *source feature*.

Redundancy: when single features barely matter
-----------------------------------------------
Even grouped, a single source feature may show (almost) no importance
when OTHER features carry the same information: shuffle the pinch
distance and the model still sees the pinch through finger angles and
fingertip positions. So we also shuffle WHOLE MODALITIES at once (every
hand column together, ...): "how much does the model need the hand at
all?" This is the most robust importance measure when features are
redundant, and it is the one to quote for modality shares.

Results are averaged over the leave-one-participant-out folds, using the
models already trained during the modality comparison (no extra training).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from src.features.window_features import STATISTICS, stat_source_columns  # noqa: E402
from src.modeling.classifiers import BASELINE_MODEL  # noqa: E402

MODALITY_COLORS = {"hand": "#3b6ea8", "face": "#c0504d", "gaze": "#4f9a5b"}


def modality_of(name: str) -> str:
    return name.split("_", 1)[0]


def source_feature(column: str, sources: set[str]) -> str:
    """'hand_pinch_index_mean' -> 'hand_pinch_index'; temporal features map to themselves."""
    for stat in STATISTICS:
        suffix = f"_{stat}"
        if column.endswith(suffix) and column[: -len(suffix)] in sources:
            return column[: -len(suffix)]
    return column


def feature_groups(columns: list[str]) -> dict[str, list[str]]:
    """Group window columns by the per-frame feature they were computed from."""
    sources = set(stat_source_columns())
    groups: dict[str, list[str]] = {}
    for column in columns:
        groups.setdefault(source_feature(column, sources), []).append(column)
    return groups


# ----------------------------------------------------------------------
# Random forest importance
# ----------------------------------------------------------------------


def forest_importance(kept: dict, columns: list[str]) -> pd.DataFrame | None:
    """Average ``feature_importances_`` of the per-fold random forests (None if no forest)."""
    values = [
        model.named_steps["clf"].feature_importances_
        for (_, name), (model, _) in kept.items() if name == "random_forest"
    ]
    if not values:
        return None
    stacked = np.vstack(values)
    table = pd.DataFrame({"feature": columns, "importance": stacked.mean(axis=0),
                          "std": stacked.std(axis=0)})
    table["modality"] = table["feature"].map(modality_of)
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------
# Grouped permutation importance
# ----------------------------------------------------------------------


def grouped_permutation_importance(
    model: Any, X: pd.DataFrame, y: np.ndarray, groups: dict[str, list[str]],
    repeats: int, rng: np.random.Generator,
) -> dict[str, list[float]]:
    """Drop in macro F1 when each group of columns is shuffled together."""
    baseline = f1_score(y, model.predict(X), average="macro", zero_division=0)
    drops: dict[str, list[float]] = {}
    values = X.to_numpy(copy=True)
    index = {column: i for i, column in enumerate(X.columns)}
    for group, columns in groups.items():
        positions = [index[column] for column in columns]
        original = values[:, positions].copy()
        drops[group] = []
        for _ in range(repeats):
            values[:, positions] = original[rng.permutation(len(values))]
            shuffled = pd.DataFrame(values, columns=X.columns, index=X.index)
            score = f1_score(y, model.predict(shuffled), average="macro", zero_division=0)
            drops[group].append(baseline - score)
        values[:, positions] = original   # restore before the next group
    return drops


def modality_groups(columns: list[str]) -> dict[str, list[str]]:
    """One group per modality: every hand_ column, every face_ column, every gaze_ column."""
    groups: dict[str, list[str]] = {}
    for column in columns:
        groups.setdefault(modality_of(column), []).append(column)
    return groups


def permutation_table(
    kept: dict, model_name: str, X: pd.DataFrame, y: np.ndarray,
    repeats: int, random_state: int, groups: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Grouped permutation importance of one model, averaged over LOPO folds.

    ``groups`` defaults to one group per source feature (see :func:`feature_groups`).
    """
    groups = groups if groups is not None else feature_groups(list(X.columns))
    rng = np.random.default_rng(random_state)
    collected: dict[str, list[float]] = {group: [] for group in groups}
    folds = [(fold, entry) for (fold, name), entry in sorted(kept.items()) if name == model_name]
    for fold, (model, test) in folds:
        drops = grouped_permutation_importance(model, X.iloc[test], y[test], groups, repeats, rng)
        for group, values in drops.items():
            collected[group].extend(values)
    table = pd.DataFrame({
        "feature": list(collected),
        "f1_drop": [np.mean(values) for values in collected.values()],
        "std": [np.std(values) for values in collected.values()],
        "n_columns": [len(groups[group]) for group in collected],
    })
    table["modality"] = table["feature"].map(modality_of)
    return table.sort_values("f1_drop", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------
# Figures and the entry point
# ----------------------------------------------------------------------


def plot_top_features(table: pd.DataFrame, value: str, xlabel: str, title: str, top_n: int, path: Path) -> Path:
    top = table.head(top_n).iloc[::-1]   # largest at the top of the chart
    figure, axis = plt.subplots(figsize=(8, 0.32 * len(top) + 1.5))
    colors = [MODALITY_COLORS.get(modality, "#888888") for modality in top["modality"]]
    axis.barh(top["feature"], top[value], xerr=top["std"], color=colors, capsize=2)
    axis.set_xlabel(xlabel)
    axis.set_title(title)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in MODALITY_COLORS.values()]
    axis.legend(handles, list(MODALITY_COLORS), loc="lower right")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def modality_shares(table: pd.DataFrame, value: str) -> pd.Series:
    """Share of the total importance belonging to each modality (negative drops count as 0)."""
    positive = table.assign(**{value: table[value].clip(lower=0)})
    totals = positive.groupby("modality")[value].sum()
    return (totals / totals.sum()).reindex(list(MODALITY_COLORS)).fillna(0.0)


def run_importance(
    X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, kept: dict, summary: pd.DataFrame,
    config: dict[str, Any], experiment: str, synthetic: bool,
    results_dir: Path, figures_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Compute, save, plot and print both importance measures for the ``all`` subset."""
    settings = config["modality"]
    top_n = settings["importance_top_n"]
    note = " (SYNTHETIC)" if synthetic else ""
    outputs: dict[str, pd.DataFrame] = {}
    print("\nFeature importance (all features):")

    forest = forest_importance(kept, list(X.columns))
    if forest is not None:
        forest.to_csv(results_dir / f"{experiment}_rf_importance.csv", index=False)
        path = plot_top_features(forest, "importance", "random forest importance",
                                 f"Top {top_n} features, random forest{note}", top_n,
                                 figures_dir / f"{experiment}_rf_importance.png")
        shares = modality_shares(forest, "importance")
        print("  Random forest importance by modality: "
              + ", ".join(f"{m} {s:.0%}" for m, s in shares.items()))
        print(f"  Figure: {path}")
        outputs["rf_importance"] = forest

    candidates = summary[(summary["subset"] == "all") & (summary["model"] != BASELINE_MODEL)]
    if candidates.empty:
        return outputs
    best = str(candidates.loc[candidates["macro_f1_mean"].idxmax(), "model"])
    repeats, seed = settings["importance_repeats"], config["random_state"]

    print(f"  Permutation importance of the best model ({best}) on left-out participants...")
    by_modality = permutation_table(kept, best, X, y, repeats, seed, modality_groups(list(X.columns)))
    by_modality.to_csv(results_dir / f"{experiment}_modality_importance.csv", index=False)
    print("  Drop in macro F1 when a WHOLE modality is shuffled: "
          + ", ".join(f"{row.feature} {row.f1_drop:.3f}" for row in by_modality.itertuples()))

    permutation = permutation_table(kept, best, X, y, repeats, seed)
    permutation.to_csv(results_dir / f"{experiment}_permutation_importance.csv", index=False)
    path = plot_top_features(permutation, "f1_drop", "drop in macro F1 when shuffled (left-out participants)",
                             f"Top {top_n} source features, permutation, {best}{note}", top_n,
                             figures_dir / f"{experiment}_permutation_importance.png")
    largest = float(permutation["f1_drop"].max())
    if largest < settings["importance_min_drop"]:
        print(f"  Single source features barely matter (largest drop {largest:.3f}): the model finds the")
        print("  same information in other, redundant features. Use the whole-modality drops above.")
    else:
        print("  Top 5 source features: " + ", ".join(permutation["feature"].head(5)))
    print(f"  Figure: {path}")
    outputs["permutation_importance"] = permutation
    outputs["modality_importance"] = by_modality
    return outputs

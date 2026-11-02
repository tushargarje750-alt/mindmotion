"""Predict the user's NEXT pointer action, before it starts.

Data: the scripted sequence tasks (Phase 4), e.g. move -> left_click -> idle.
Every step boundary is one *transition*: knowing what happened up to now,
predict the next step's action.

Methods compared
----------------
1. ``baseline``  - always rank actions by how often they come next overall.
2. ``markov1``   - first-order Markov chain, P(next | current).
3. ``markov2``   - second-order Markov chain, P(next | previous, current).
4. ``early_<model>_<features>`` - a classifier that sees the window
   features of the last ~1 second BEFORE the next action starts, plus the
   current action (one-hot encoded: one 0/1 column per action).
   Rationale: **the eyes usually reach the next target before the hand
   moves.** If gaze features from that last second predict the next
   action better than the action history alone, the system could prepare
   for an action before it happens. Comparing feature sets (gaze vs hand
   vs face vs all) tests which modality carries this early signal.
5. ``hybrid``    - combines the second-order Markov prior with the
   classifier as a weighted product of probabilities::

        P(next) ~ P_markov(next) ^ w  *  P_classifier(next) ^ (1 - w)

   w = 1 trusts only the history, w = 0 only the current features. The
   weight is chosen on the TRAINING participants with out-of-fold
   predictions, never on the test person.

No peeking at the future
------------------------
The feature window ends strictly before the next step's first frame, so
the classifier never sees any of the action it has to predict. The task
name is never used as a feature (it would give the answer away).

Metrics
-------
* **Top-1 accuracy:** the most probable action was the right one.
* **Top-3 accuracy:** the right action was among the 3 most probable.
  Relevant for an interface that could *prepare* a few likely actions.
* **Macro F1** of the top-1 predictions.
* **Top-1 on ambiguous transitions:** only the transitions whose history
  (previous + current action) is followed by different actions in the
  data. A history-only model must guess there; features can help.
All with leave-one-participant-out, mean +/- std over participants.

Run::

    python -m src.sequence.next_action --synthetic --quick
    python -m src.sequence.next_action --synthetic
    python -m src.sequence.next_action                  # real data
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
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut  # noqa: E402

from src.features.window_features import compute_window_features, window_feature_names  # noqa: E402
from src.modeling.modality_comparison import (  # noqa: E402
    out_of_fold_probabilities,
    predict_probabilities,
    subset_columns,
)
from src.modeling.train import tune_and_fit  # noqa: E402
from src.sequence.markov import START, MarkovPredictor, frequency_prior, plot_transitions  # noqa: E402

CURRENT_PREFIX = "cur_"     # one-hot columns of the current action
TRANSITION_META = ["meta_participant", "meta_session", "meta_trial", "meta_task", "meta_step",
                   "prev_action", "current_action", "next_action", "meta_lead_frames"]


# ----------------------------------------------------------------------
# 1. From the frame table to transitions
# ----------------------------------------------------------------------


def lead_window(step_frames: pd.DataFrame, next_start_ms: float, lead_seconds: float) -> pd.DataFrame:
    """Frames of the current step in the last ``lead_seconds`` before the next step starts.

    Strictly BEFORE ``next_start_ms``: no frame of the next action is included.
    """
    times = step_frames["meta_timestamp_ms"]
    keep = (times >= next_start_ms - lead_seconds * 1000.0) & (times < next_start_ms)
    return step_frames[keep]


def extract_transitions(frames: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """One row per step boundary in the sequence tasks, with lead-window features.

    Uses only 'active' frames of 'sequence' sessions. Each repetition of a task
    is identified by (participant, session, trial); its steps are 0, 1, 2, ...
    """
    settings = config["next_action"]
    active = frames[(frames["meta_session_type"] == "sequence") & (frames["meta_phase"] == "active")]
    rows, skipped = [], 0

    for (participant, session, trial), task_frames in active.groupby(
        ["meta_participant", "meta_session", "meta_trial"], sort=False
    ):
        task_frames = task_frames.sort_values("meta_timestamp_ms")
        steps = sorted(task_frames["meta_step"].unique())
        actions = {step: task_frames.loc[task_frames["meta_step"] == step, "meta_intent"].iloc[0]
                   for step in steps}
        for position, step in enumerate(steps[:-1]):
            following = steps[position + 1]
            if following != step + 1:
                continue   # a missing step (should not happen) breaks the chain
            next_start = task_frames.loc[task_frames["meta_step"] == following, "meta_timestamp_ms"].min()
            window = lead_window(task_frames[task_frames["meta_step"] == step], next_start,
                                 settings["lead_seconds"])
            if len(window) < settings["min_frames"]:
                skipped += 1
                continue
            rows.append({
                "meta_participant": participant, "meta_session": session, "meta_trial": int(trial),
                "meta_task": task_frames["meta_task"].iloc[0], "meta_step": int(step),
                "prev_action": actions[steps[position - 1]] if position > 0 else START,
                "current_action": actions[step], "next_action": actions[following],
                "meta_lead_frames": len(window),
                **compute_window_features(window, config["windows"]),
            })
    if skipped:
        print(f"  skipped {skipped} transitions with fewer than {settings['min_frames']} frames "
              f"in the last {settings['lead_seconds']} s")
    return pd.DataFrame(rows, columns=TRANSITION_META + window_feature_names())


def add_current_action(X: pd.DataFrame, current: pd.Series, states: list[str]) -> pd.DataFrame:
    """Append one 0/1 column per action: which action is happening now (one-hot encoding)."""
    one_hot = pd.DataFrame(
        {f"{CURRENT_PREFIX}{state}": (current.to_numpy() == state).astype(float) for state in states},
        index=X.index,
    )
    return pd.concat([X, one_hot], axis=1)


# ----------------------------------------------------------------------
# 2. Metrics and combining probabilities
# ----------------------------------------------------------------------


def top_k_accuracy(probabilities: np.ndarray, y_true: np.ndarray, states: list[str], k: int) -> float:
    """Fraction of rows whose true action is among the k most probable."""
    position = {state: i for i, state in enumerate(states)}
    true_columns = np.array([position[label] for label in y_true])
    # Rank of the true action = how many actions got a strictly higher probability.
    true_probabilities = probabilities[np.arange(len(y_true)), true_columns]
    better = (probabilities > true_probabilities[:, None]).sum(axis=1)
    return float((better < k).mean())


def evaluate(probabilities: np.ndarray, y_true: np.ndarray, states: list[str], k: int) -> dict[str, float]:
    y_pred = np.asarray(states)[probabilities.argmax(axis=1)]
    return {
        "top1": float((y_pred == y_true).mean()),
        f"top{k}": top_k_accuracy(probabilities, y_true, states, k),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def combine(markov: np.ndarray, classifier: np.ndarray, weight: float) -> np.ndarray:
    """Weighted product of two probability tables, renormalized (computed in log space)."""
    eps = 1e-9
    log_p = weight * np.log(markov + eps) + (1 - weight) * np.log(classifier + eps)
    log_p -= log_p.max(axis=1, keepdims=True)          # avoid overflow before exp
    p = np.exp(log_p)
    return p / p.sum(axis=1, keepdims=True)


def choose_weight(
    markov: np.ndarray, classifier: np.ndarray, y_true: np.ndarray, states: list[str], weights: list[float]
) -> float:
    """The weight whose combination gives the true actions the highest average log-probability.

    Log-probability (rather than accuracy) uses the full probabilities, so it
    still discriminates between weights when accuracies tie on little data.
    """
    position = {state: i for i, state in enumerate(states)}
    rows, columns = np.arange(len(y_true)), np.array([position[label] for label in y_true])
    scores = [np.log(combine(markov, classifier, w)[rows, columns] + 1e-9).mean() for w in weights]
    return float(weights[int(np.argmax(scores))])


def out_of_fold_markov(
    table: pd.DataFrame, groups: np.ndarray, states: list[str], alpha: float, n_splits: int
) -> np.ndarray:
    """Second-order Markov probabilities for training rows, each from a chain fitted on OTHER participants."""
    result = np.zeros((len(table), len(states)))
    for fit_rows, predict_rows in GroupKFold(n_splits=n_splits).split(table, groups=groups):
        fit, predict = table.iloc[fit_rows], table.iloc[predict_rows]
        chain = MarkovPredictor(states, 2, alpha).fit(
            fit["prev_action"].tolist(), fit["current_action"].tolist(), fit["next_action"].tolist())
        result[predict_rows] = chain.predict_proba(
            predict["prev_action"].tolist(), predict["current_action"].tolist())
    return result


# ----------------------------------------------------------------------
# 3. Leave-one-participant-out
# ----------------------------------------------------------------------


def feature_matrix(table: pd.DataFrame, prefixes: list[str], states: list[str]) -> pd.DataFrame:
    columns = subset_columns(list(table.columns), prefixes)
    return add_current_action(table[columns].astype(float), table["current_action"], states)


def ambiguous_contexts(table: pd.DataFrame) -> np.ndarray:
    """True for transitions whose (previous, current) context is followed by MORE than one action.

    For these, even a perfect history-only model must guess: e.g. after
    "move -> right_click" the scripts continue with either "move" or
    "cancel". Only the person's behaviour in the last second (where are
    the eyes going?) can tell them apart. This is where early prediction
    from features can beat the Markov chain.
    """
    distinct = table.groupby(["prev_action", "current_action"])["next_action"].transform("nunique")
    return (distinct > 1).to_numpy()


def run_lopo(table: pd.DataFrame, config: dict[str, Any], quick: bool) -> pd.DataFrame:
    """Every method on every left-out participant. Returns one row per (fold, method).

    Besides overall scores, ``top1_ambiguous`` is the top-1 accuracy on the
    transitions whose history alone cannot determine the next action.
    """
    settings = config["next_action"]
    states, k, alpha = list(config["intents"]), settings["top_k"], settings["markov_alpha"]
    groups = table["meta_participant"].astype(str).to_numpy()
    y = table["next_action"].to_numpy()
    matrices = {name: feature_matrix(table, prefixes, states)
                for name, prefixes in settings["feature_sets"].items()}
    hybrid_key = (settings["hybrid_model"], settings["hybrid_features"])
    ambiguous = ambiguous_contexts(table)
    rows = []
    n_folds = len(np.unique(groups))

    for fold, (train, test) in enumerate(LeaveOneGroupOut().split(table, y, groups)):
        person = groups[test][0]
        fit, held = table.iloc[train], table.iloc[test]
        probabilities: dict[str, np.ndarray] = {}

        prior = frequency_prior(fit["next_action"].tolist(), states, alpha)
        probabilities["baseline"] = np.tile(prior, (len(test), 1))
        for order in (1, 2):
            chain = MarkovPredictor(states, order, alpha).fit(
                fit["prev_action"].tolist(), fit["current_action"].tolist(), fit["next_action"].tolist())
            probabilities[f"markov{order}"] = chain.predict_proba(
                held["prev_action"].tolist(), held["current_action"].tolist())

        chosen_params = {}
        for model_name in settings["models"]:
            for set_name, X in matrices.items():
                model, chosen = tune_and_fit(model_name, X.iloc[train], y[train], groups[train],
                                             config, quick, probability=True)
                probabilities[f"early_{model_name}_{set_name}"] = predict_probabilities(
                    model, X.iloc[test], states)
                chosen_params[(model_name, set_name)] = chosen

        # Hybrid: weight chosen on out-of-fold predictions of the TRAINING participants.
        model_name, set_name = hybrid_key
        n_splits = min(config["modeling"]["inner_cv_folds"], len(np.unique(groups[train])))
        weight = 1.0
        if n_splits >= 2 and (model_name, set_name) in chosen_params:
            markov_oof = out_of_fold_markov(fit, groups[train], states, alpha, n_splits)
            classifier_oof = out_of_fold_probabilities(
                model_name, chosen_params[(model_name, set_name)],
                matrices[set_name].iloc[train], y[train], groups[train], states, config)
            weight = choose_weight(markov_oof, classifier_oof, y[train], states, settings["hybrid_weights"])
            probabilities["hybrid"] = combine(
                probabilities["markov2"], probabilities[f"early_{model_name}_{set_name}"], weight)

        summary = []
        test_ambiguous = ambiguous[test]
        for method, probs in probabilities.items():
            metrics = evaluate(probs, y[test], states, k)
            correct = np.asarray(states)[probs.argmax(axis=1)] == y[test]
            metrics["top1_ambiguous"] = float(correct[test_ambiguous].mean()) if test_ambiguous.any() else np.nan
            rows.append({"fold": fold, "test_participant": person, "method": method,
                         "n_transitions": len(test), "n_ambiguous": int(test_ambiguous.sum()),
                         "hybrid_weight": weight if method == "hybrid" else np.nan, **metrics})
            if method in ("baseline", "markov1", "markov2", "hybrid") or method.endswith("_all"):
                summary.append(f"{method} {metrics['top1']:.2f}")
        print(f"  fold {fold + 1}/{n_folds} (test = {person}, {len(test)} transitions, "
              f"hybrid w = {weight:.1f}): " + " | ".join(summary))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 4. Summary, figures, command line
# ----------------------------------------------------------------------


def summary_metrics(k: int) -> list[str]:
    return ["top1", f"top{k}", "macro_f1", "top1_ambiguous"]


def summarize(folds: pd.DataFrame, k: int) -> pd.DataFrame:
    metrics = summary_metrics(k)
    grouped = folds.groupby("method")[metrics]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=0).add_suffix("_std"))
    return summary.sort_values("top1_mean", ascending=False)


def plot_comparison(summary: pd.DataFrame, k: int, title: str, path: Path) -> Path:
    """Top-1 and top-k accuracy per method, with std over participants as error bars."""
    order = summary.index.tolist()
    positions = np.arange(len(order))
    figure, axis = plt.subplots(figsize=(8.5, 0.55 * len(order) + 1.8))
    bars = [("top1", "top-1", "#3b6ea8"), (f"top{k}", f"top-{k}", "#a9c4e4"),
            ("top1_ambiguous", "top-1, ambiguous history", "#e08a3c")]
    height = 0.27
    for offset, (metric, label, color) in zip((-height, 0.0, height), bars):
        if summary[f"{metric}_mean"].isna().all():
            continue
        axis.barh(positions + offset, summary[f"{metric}_mean"].fillna(0), height,
                  xerr=summary[f"{metric}_std"].fillna(0), color=color, capsize=2, label=label)
    if "baseline" in summary.index:
        axis.axvline(summary.loc["baseline", "top1_mean"], color="#999999", linestyle="--", linewidth=1)
    axis.set_yticks(positions)
    axis.set_yticklabels(order)
    axis.invert_yaxis()
    axis.set_xlim(0, 1.05)
    axis.set_xlabel("accuracy on left-out participants")
    axis.legend(loc="lower right")
    axis.set_title(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def format_summary(summary: pd.DataFrame, k: int) -> str:
    table = pd.DataFrame(index=summary.index)
    for metric in summary_metrics(k):
        table[metric] = ["-" if np.isnan(m) else f"{m:.3f} +/- {s:.3f}" for m, s in
                         zip(summary[f"{metric}_mean"], summary[f"{metric}_std"])]
    return table.to_string()


def run(
    frames: pd.DataFrame, config: dict[str, Any], quick: bool, experiment: str, synthetic: bool,
    results_dir: Path, figures_dir: Path,
) -> dict[str, pd.DataFrame]:
    settings = config["next_action"]
    k = settings["top_k"]
    table = extract_transitions(frames, config)
    participants = sorted(table["meta_participant"].unique()) if len(table) else []
    if len(participants) < 2:
        raise ValueError(
            f"Next-action prediction needs sequence recordings from at least 2 participants; "
            f"found {participants or 'none'}."
        )
    print(f"{experiment}: {len(table)} transitions from {len(participants)} participants "
          f"{'(quick: no tuning)' if quick else ''}")

    states = list(config["intents"])
    chain = MarkovPredictor(states, 1, settings["markov_alpha"]).fit(
        table["prev_action"].tolist(), table["current_action"].tolist(), table["next_action"].tolist())
    note = " (SYNTHETIC)" if synthetic else ""
    transitions_figure = plot_transitions(
        chain.transition_table(), table["current_action"].value_counts(),
        f"First-order transitions, all participants{note}",
        figures_dir / f"{experiment}_transitions.png")

    folds = run_lopo(table, config, quick)
    folds["synthetic"] = synthetic
    summary = summarize(folds, k)

    results_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(results_dir / f"{experiment}_folds.csv", index=False)
    summary.to_csv(results_dir / f"{experiment}_summary.csv")
    chain.transition_table().to_csv(results_dir / f"{experiment}_transitions.csv")
    comparison_figure = plot_comparison(summary, k, f"Next-action prediction, leave-one-participant-out{note}",
                                        figures_dir / f"{experiment}_comparison.png")

    print("\nMean +/- std over left-out participants (best top-1 first):")
    print(format_summary(summary, k))
    n_ambiguous = int(ambiguous_contexts(table).sum())
    print(f"\ntop1_ambiguous = accuracy on the {n_ambiguous} of {len(table)} transitions whose history"
          " (previous + current action) is followed by more than one action;")
    print("history alone must guess there, so this is where early features can beat the Markov chain.")
    weights = folds.loc[folds["method"] == "hybrid", "hybrid_weight"].dropna()
    if len(weights):
        print(f"\nHybrid weight on the Markov prior per fold: {', '.join(f'{w:.1f}' for w in weights)}"
              "  (1 = history only, 0 = features only)")
    print(f"\nResults: {results_dir / (experiment + '_summary.csv')}")
    print(f"Figure:  {transitions_figure}")
    print(f"Figure:  {comparison_figure}")
    return {"transitions": table, "folds": folds, "summary": summary}


def main() -> int:
    from src.config import load_config, project_path

    parser = argparse.ArgumentParser(description="Compare next-action predictors on the sequence tasks.")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--synthetic", action="store_true", help="Use the synthetic frame table.")
    parser.add_argument("--frames", default=None, help="Path to a frame_features.parquet.")
    parser.add_argument("--quick", action="store_true", help="Skip hyperparameter tuning.")
    parser.add_argument("--experiment", default=None, help="Name for result files (default: next_action_<synthetic|real>).")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.frames:
        path = Path(args.frames)
    elif args.synthetic:
        path = project_path(config["synthetic"]["output_root"]) / "processed" / "frame_features.parquet"
    else:
        path = project_path(config["paths"]["processed_data"]) / "frame_features.parquet"
    if not path.exists():
        print(f"Frame table not found: {path}")
        print("Build it first:  python -m src.dataset.build_dataset" + (" --synthetic" if args.synthetic else ""))
        return 1

    frames = pd.read_parquet(path)
    synthetic = bool(frames["meta_synthetic"].any())
    experiment = args.experiment or f"next_action_{'synthetic' if synthetic else 'real'}"
    started = time.perf_counter()
    try:
        run(frames, config, args.quick, experiment, synthetic,
            project_path(config["paths"]["results"]), project_path(config["paths"]["figures"]))
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    if synthetic:
        print("\nREMINDER: synthetic data - the fake people follow fixed scripts, so these numbers"
              " only show that the pipeline works.")
    print(f"Finished in {time.perf_counter() - started:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

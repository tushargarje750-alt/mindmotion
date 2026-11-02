"""Train the models used by the live demo, from whatever real data exists.

Why a separate trainer?
-----------------------
``src.modeling.train`` EVALUATES models with leave-one-participant-out,
which needs at least 2 participants. The live demo only needs good
models, not an evaluation, and you may want to try the demo on yourself
before your teammates have recorded. So this script trains on ALL
available windows, from one participant or many, with no held-out test.

Important: with one participant, the result is a **personal model**: it
should work well for that person and probably worse for anyone else.
How well it generalizes to new people is exactly what the Phase 5/6
leave-one-participant-out numbers measure; this script does not.

What goes into ``models/trained/demo.joblib``
--------------------------------------------
* one intent classifier per feature set (``all``, ``hand``, ``face``,
  ``gaze``), so the demo can switch modality live (keys 1-4),
* the second-order Markov chain for next-action prediction (if sequence
  recordings exist),
* a next-action classifier on lead-window features + current action
  (if there are at least ``demo.min_next_transitions`` transitions).

Run::

    python -m src.demo.train_demo              # real data (data/processed)
    python -m src.demo.train_demo --synthetic  # fake data, to test the demo code only
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.modeling.modality_comparison import subset_columns
from src.modeling.train import feature_columns, tune_and_fit
from src.sequence.markov import MarkovPredictor
from src.sequence.next_action import extract_transitions, feature_matrix

DEMO_MODALITIES = ["all", "hand", "face", "gaze"]


def intent_training_rows(windows: pd.DataFrame) -> pd.DataFrame:
    """Single-intent trial windows (the cleanest labels); all windows if there are no trials."""
    trials = windows[windows["meta_session_type"] == "trials"]
    return trials if len(trials) else windows


def build_demo_bundle(
    windows: pd.DataFrame, frames: pd.DataFrame | None, config: dict[str, Any],
    model_name: str, quick: bool,
) -> dict[str, Any]:
    """Train every model the demo needs and return them in one dictionary."""
    rows = intent_training_rows(windows)
    states = list(config["intents"])
    labels = [intent for intent in states if intent in set(rows["meta_intent"])]
    y = rows["meta_intent"].to_numpy()
    groups = rows["meta_participant"].astype(str).to_numpy()
    all_features = feature_columns(rows)
    subsets = config["modality"]["subsets"]

    bundle: dict[str, Any] = {
        "states": states, "model_name": model_name, "intent": {},
        "participants": sorted(set(groups)), "synthetic": bool(rows["meta_synthetic"].any()),
        "created": datetime.now().isoformat(timespec="seconds"),
        "n_windows": int(len(rows)), "markov": None, "next_classifier": None,
    }
    for modality in DEMO_MODALITIES:
        columns = subset_columns(all_features, subsets[modality])
        model, params = tune_and_fit(model_name, rows[columns].astype(float), y, groups,
                                     config, quick, probability=True)
        bundle["intent"][modality] = {"model": model, "features": columns, "labels": labels,
                                      "params": params}
        print(f"  intent model ({modality:4s}): {len(columns)} features, {len(labels)} intents")

    if frames is None:
        print("  no frame table: next-action prediction disabled")
        return bundle
    transitions = extract_transitions(frames, config)
    if transitions.empty:
        print("  no sequence-task recordings: next-action prediction disabled")
        return bundle

    settings = config["next_action"]
    bundle["markov"] = MarkovPredictor(states, 2, settings["markov_alpha"]).fit(
        transitions["prev_action"].tolist(), transitions["current_action"].tolist(),
        transitions["next_action"].tolist())
    print(f"  Markov chain: {len(transitions)} transitions")

    if len(transitions) >= config["demo"]["min_next_transitions"]:
        X = feature_matrix(transitions, subsets["all"], states)
        model, _ = tune_and_fit(model_name, X, transitions["next_action"].to_numpy(),
                                transitions["meta_participant"].astype(str).to_numpy(),
                                config, quick, probability=True)
        bundle["next_classifier"] = {"model": model, "features": list(X.columns)}
        print("  next-action classifier: trained (combined with the Markov chain live)")
    else:
        print(f"  next-action classifier: skipped (fewer than {config['demo']['min_next_transitions']}"
              " transitions); the demo uses the Markov chain alone")
    return bundle


def print_training_data(rows: pd.DataFrame) -> None:
    counts = rows["meta_intent"].value_counts()
    print("Training windows per intent: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    if counts.min() < 30:
        print("Warning: some intents have fewer than 30 windows. Record a full session"
              " (python -m src.collection.prompted_recorder) for a usable demo.")


def main() -> int:
    from src.config import load_config, project_path

    parser = argparse.ArgumentParser(description="Train the models used by the live demo (no evaluation).")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--synthetic", action="store_true", help="Train on synthetic data (tests the code only).")
    parser.add_argument("--model", default=None, help="Classifier (default: demo.model in config).")
    parser.add_argument("--quick", action="store_true", help="Skip hyperparameter tuning.")
    parser.add_argument("--out", default=None, help="Where to save the bundle (default: demo.model_path).")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.synthetic:
        folder = project_path(config["synthetic"]["output_root"]) / "processed"
    else:
        folder = project_path(config["paths"]["processed_data"])
    windows_path, frames_path = folder / "window_features.parquet", folder / "frame_features.parquet"
    if not windows_path.exists():
        print(f"Window table not found: {windows_path}")
        print("Build it first:  python -m src.dataset.build_dataset" + (" --synthetic" if args.synthetic else ""))
        return 1

    windows = pd.read_parquet(windows_path)
    frames = pd.read_parquet(frames_path) if frames_path.exists() else None
    model_name = args.model or config["demo"]["model"]
    rows = intent_training_rows(windows)
    participants = sorted(rows["meta_participant"].unique())
    print(f"Training the demo model ({model_name}) on {len(rows)} windows from "
          f"{len(participants)} participant(s): {', '.join(participants)}")
    print_training_data(rows)

    started = time.perf_counter()
    bundle = build_demo_bundle(windows, frames, config, model_name, args.quick)
    out = Path(args.out) if args.out else project_path(config["demo"]["model_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    print(f"\nSaved {out}  ({time.perf_counter() - started:.0f} s)")
    if len(participants) == 1:
        print("Note: trained on ONE person - a personal model. It may work poorly for others.")
    if bundle["synthetic"]:
        print("Note: synthetic training data - this demo model will NOT work on a real webcam.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

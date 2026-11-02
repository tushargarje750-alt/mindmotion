"""Tests for the within-person check (split by trial, never by window)."""

import numpy as np
import pandas as pd

from src.config import load_config
from src.modeling.personal_check import personal_predictions, top_confusions

CONFIG = load_config()


def one_person_windows(trials_per_intent: int = 4, windows_per_trial: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows, trial = [], 0
    for label, intent in enumerate(CONFIG["intents"]):
        for _ in range(trials_per_intent):
            for _ in range(windows_per_trial):
                rows.append({"meta_participant": "P01", "meta_session": "S1", "meta_trial": trial,
                             "meta_session_type": "trials", "meta_intent": intent,
                             "meta_target_zone": 4, "meta_synthetic": False,
                             "hand_a": label + rng.normal(0, 0.2), "face_b": rng.normal(), "gaze_c": rng.normal()})
            trial += 1
    return pd.DataFrame(rows)


def test_every_window_is_predicted_by_a_model_that_never_saw_its_trial(monkeypatch) -> None:
    from src.modeling import personal_check

    seen = []
    original = personal_check.tune_and_fit

    def spy(name, X, y, groups, config, quick, probability=False):
        seen.append(set(groups))
        return original(name, X, y, groups, config, quick, probability)

    monkeypatch.setattr(personal_check, "tune_and_fit", spy)
    y, predicted, labels = personal_predictions(one_person_windows(), "P01", CONFIG,
                                                "random_forest", ["hand_"], n_splits=4)
    assert len(seen) == 4
    all_trials = set().union(*seen)
    for trials in seen:
        assert trials < all_trials                       # each model misses some trials entirely
    assert (predicted == y).mean() > 0.9                  # hand_a separates the intents


def test_top_confusions() -> None:
    y = np.array(["a"] * 10 + ["b"] * 10)
    p = np.array(["a"] * 7 + ["b"] * 3 + ["b"] * 10)
    assert top_confusions(y, p)[0] == ("a", "b", 0.3)

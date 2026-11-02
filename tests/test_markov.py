"""Tests for the Markov chains (hand-computed examples)."""

import numpy as np
import pandas as pd
import pytest

from src.sequence.markov import START, MarkovPredictor, frequency_prior, plot_transitions

STATES = ["a", "b", "c"]


def test_first_order_with_laplace_smoothing() -> None:
    # From "a": twice to "b", once to "c".
    chain = MarkovPredictor(STATES, 1, alpha=1.0).fit(
        [START, START, START], ["a", "a", "a"], ["b", "b", "c"])
    p = chain.predict_proba([START], ["a"])[0]
    # (count + 1) / (3 + 1 * 3): a -> a = 1/6, a -> b = 3/6, a -> c = 2/6
    np.testing.assert_allclose(p, [1 / 6, 3 / 6, 2 / 6])


def test_unseen_current_state_gives_uniform_probabilities() -> None:
    chain = MarkovPredictor(STATES, 1, alpha=1.0).fit([START], ["a"], ["b"])
    np.testing.assert_allclose(chain.predict_proba([START], ["c"])[0], [1 / 3] * 3)


def test_rows_sum_to_one_and_nothing_is_impossible() -> None:
    chain = MarkovPredictor(STATES, 2, alpha=0.5).fit(["x", "a"], ["a", "b"], ["b", "c"])
    p = chain.predict_proba(["x", "a", "zzz"], ["a", "b", "c"])
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert (p > 0).all()


def test_second_order_uses_the_previous_action() -> None:
    # After "a", the current "b" is followed by "c"; after "c", the current "b" is followed by "a".
    previous = ["a"] * 5 + ["c"] * 5
    current = ["b"] * 10
    following = ["c"] * 5 + ["a"] * 5
    first = MarkovPredictor(STATES, 1, 1.0).fit(previous, current, following)
    second = MarkovPredictor(STATES, 2, 1.0).fit(previous, current, following)
    # First order cannot tell the two cases apart ...
    np.testing.assert_allclose(first.predict_proba(["a"], ["b"]), first.predict_proba(["c"], ["b"]))
    # ... second order can.
    assert STATES[second.predict_proba(["a"], ["b"])[0].argmax()] == "c"
    assert STATES[second.predict_proba(["c"], ["b"])[0].argmax()] == "a"


def test_second_order_falls_back_to_first_order_for_unseen_context() -> None:
    previous, current, following = ["a", "a"], ["b", "b"], ["c", "c"]
    first = MarkovPredictor(STATES, 1, 1.0).fit(previous, current, following)
    second = MarkovPredictor(STATES, 2, 1.0).fit(previous, current, following)
    np.testing.assert_allclose(second.predict_proba(["never_seen"], ["b"]),
                               first.predict_proba(["never_seen"], ["b"]))


def test_second_order_smoothing_formula() -> None:
    # Context (a, b) seen once, followed by c. K = 3, alpha = 1 -> strength 3.
    second = MarkovPredictor(STATES, 2, 1.0).fit(["a"], ["b"], ["c"])
    first_row = second.first[STATES.index("b")]       # (0+1, 0+1, 1+1) / 4
    expected = (np.array([0, 0, 1]) + 3 * first_row) / (1 + 3)
    np.testing.assert_allclose(second.predict_proba(["a"], ["b"])[0], expected)


def test_order_must_be_one_or_two() -> None:
    with pytest.raises(ValueError):
        MarkovPredictor(STATES, 3, 1.0)


def test_frequency_prior() -> None:
    np.testing.assert_allclose(frequency_prior(["a", "a", "b"], STATES, 0.0), [2 / 3, 1 / 3, 0])


def test_transition_heatmap_is_written(tmp_path) -> None:
    chain = MarkovPredictor(STATES, 1, 1.0).fit([START, START], ["a", "b"], ["b", "c"])
    counts = pd.Series(["a", "b"]).value_counts()
    path = plot_transitions(chain.transition_table(), counts, "test", tmp_path / "t.png")
    assert path.exists()

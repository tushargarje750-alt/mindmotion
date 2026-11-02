"""Markov chains: predict the next action from the previous action(s).

The idea
--------
People use a pointer in recognizable patterns: after *move* usually comes
a *click*, after a *drag* usually *idle*. A **Markov chain** captures
this with probabilities estimated by counting:

* **First order:**  P(next | current)
  "Of all the times the user was moving, how often did a left click follow?"
* **Second order:** P(next | previous, current)
  Remembers one more step: "move -> left_click" may be followed by
  something different than "drag -> left_click".

Laplace smoothing
-----------------
With little data, many transitions are never observed, and plain counting
would give them probability 0 ("impossible"). One unseen event in the
test data would then make the model infinitely wrong. **Laplace
(additive) smoothing** pretends every possible transition was seen
``alpha`` extra times::

    P(next | current) = (count(current -> next) + alpha) / (count(current) + alpha * K)

where K is the number of states. Rare transitions get a small, non-zero
probability; frequent ones barely change.

Smoothing the second order toward the first order
-------------------------------------------------
A second-order chain has K x K contexts (previous, current), so most are
seen only a few times or never. Instead of smoothing toward "every next
action equally likely", we smooth toward the FIRST-order estimate::

    P2(next | prev, cur) = (count(prev, cur -> next) + alpha*K * P1(next | cur))
                           / (count(prev, cur) + alpha*K)

For a context never seen, this is exactly P1: the model falls back to
what it knows about the current action alone. The more often a context
was seen, the more its own counts take over.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

START = "START"   # the "previous action" before a task's first step


class MarkovPredictor:
    """First- or second-order Markov chain over a fixed list of states."""

    def __init__(self, states: list[str], order: int, alpha: float) -> None:
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        self.states = list(states)
        self.index = {state: i for i, state in enumerate(self.states)}
        self.order = order
        self.alpha = alpha
        self.first: np.ndarray | None = None              # K x K, rows = current
        self.second: dict[tuple[str, str], np.ndarray] = {}

    def fit(self, previous: list[str], current: list[str], following: list[str]) -> "MarkovPredictor":
        """Count transitions. ``previous`` may contain START."""
        K = len(self.states)
        counts = np.zeros((K, K))
        pair_counts: dict[tuple[str, str], np.ndarray] = {}
        for prev, cur, nxt in zip(previous, current, following):
            counts[self.index[cur], self.index[nxt]] += 1
            pair_counts.setdefault((prev, cur), np.zeros(K))[self.index[nxt]] += 1

        # First order with Laplace smoothing (an unseen row becomes uniform).
        self.first = (counts + self.alpha) / (counts.sum(axis=1, keepdims=True) + self.alpha * K)

        # Second order, smoothed toward the first order (see module docstring).
        strength = self.alpha * K
        self.second = {
            (prev, cur): (row + strength * self.first[self.index[cur]]) / (row.sum() + strength)
            for (prev, cur), row in pair_counts.items()
        }
        return self

    def predict_proba(self, previous: list[str], current: list[str]) -> np.ndarray:
        """Probability of every state being next: shape (n, K), rows sum to 1."""
        if self.first is None:
            raise RuntimeError("Call fit() first.")
        rows = []
        for prev, cur in zip(previous, current):
            first = self.first[self.index[cur]]
            if self.order == 1:
                rows.append(first)
            else:
                rows.append(self.second.get((prev, cur), first))
        return np.vstack(rows)

    def transition_table(self) -> pd.DataFrame:
        """First-order matrix as a table: rows = current action, columns = next action."""
        return pd.DataFrame(self.first, index=self.states, columns=self.states)


def frequency_prior(following: list[str], states: list[str], alpha: float) -> np.ndarray:
    """How often each state is the next action overall (the 'always guess the most common' baseline)."""
    counts = pd.Series(following).value_counts().reindex(states).fillna(0).to_numpy(dtype=float)
    return (counts + alpha) / (counts.sum() + alpha * len(states))


def plot_transitions(
    table: pd.DataFrame, counts: pd.Series, title: str, path: Path
) -> Path:
    """Heatmap of P(next | current). Rows never observed as 'current' are left out."""
    seen = [state for state in table.index if counts.get(state, 0) > 0]
    shown = table.loc[seen]
    figure, axis = plt.subplots(figsize=(0.9 * len(table.columns) + 2.5, 0.7 * len(seen) + 2))
    sns.heatmap(shown, annot=True, fmt=".2f", cmap="Purples", vmin=0, vmax=1,
                cbar_kws={"label": "P(next | current)"}, ax=axis)
    axis.set_yticklabels([f"{state} (n={int(counts[state])})" for state in seen], rotation=0)
    axis.set_xlabel("next action")
    axis.set_ylabel("current action")
    axis.set_title(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path

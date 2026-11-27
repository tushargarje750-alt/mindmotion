"""Tests for the step score of scripts/make_replay_demo.py (no recordings or model needed)."""

from scripts.make_replay_demo import steps_shown

# (timestamp in ms, true intent, displayed intent). The display trails the steps:
# "scroll" appears during the scroll step, "move" only after the move step ended.
HISTORY = [
    (0, "(ready)", None),
    (100, "scroll", None),
    (1500, "scroll", "scroll"),
    (3000, "scroll", "scroll"),
    (3033, "move", "scroll"),
    (6000, "move", "scroll"),
    (6033, "(rest)", "scroll"),
    (6500, "(rest)", "move"),
    (8000, "(ready)", "move"),
]


def test_step_shown_only_during_the_step():
    assert steps_shown(HISTORY, after_ms=0) == (1, 2)


def test_step_shown_shortly_after_the_step_counts_with_a_margin():
    assert steps_shown(HISTORY, after_ms=1000) == (2, 2)


def test_repeated_intent_after_a_pause_is_a_new_step():
    history = [(0, "scroll", "scroll"), (100, "(rest)", None), (200, "scroll", None)]
    assert steps_shown(history, after_ms=0) == (1, 2)

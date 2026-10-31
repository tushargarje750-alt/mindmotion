"""Plan WHAT a participant does and WHEN (no camera or window code here).

Good data collection design
---------------------------
* **Balanced classes:** every intent is performed the same number of
  times. A classifier trained on unbalanced data learns to favour the
  frequent classes.
* **Random order:** if intents always came in the same order, the
  classifier could learn "what comes after cancel" or the participant's
  growing tiredness instead of the gesture itself.
* **Random target positions:** the target circle appears in a random zone
  so hand and gaze features do not get tied to one screen position.
* **Fixed timeline:** every trial has the same "get ready -> act -> rest"
  structure, so we know exactly which frames to label.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NO_TARGET = -1


@dataclass(frozen=True)
class Trial:
    """One single-intent trial."""

    index: int
    intent: str
    target_zone: int


@dataclass(frozen=True)
class SequenceStep:
    intent: str
    target_zone: int


@dataclass(frozen=True)
class SequenceTrial:
    """One repetition of a scripted multi-step task."""

    index: int
    task: str
    steps: tuple[SequenceStep, ...]


def plan_trials(intents: list[str], reps: int, rng: np.random.Generator) -> list[Trial]:
    """Balanced, shuffled list of trials: every intent exactly ``reps`` times.

    ``idle`` has no target (the participant looks away); every other intent
    gets a random target zone 0-8.
    """
    order = [intent for intent in intents for _ in range(reps)]
    rng.shuffle(order)
    trials = []
    for index, intent in enumerate(order):
        zone = NO_TARGET if intent == "idle" else int(rng.integers(0, 9))
        trials.append(Trial(index=index, intent=intent, target_zone=zone))
    return trials


def step_target(intent: str, current: int, rng: np.random.Generator) -> int:
    """Which target a sequence step uses.

    ``move`` and ``scroll`` go somewhere new; clicks, drags, cancel and
    confusion act on the current target (that is what makes the sequence
    meaningful: "move to X, then click X").
    """
    if intent in ("move", "scroll") or current < 0:
        return int(rng.integers(0, 9))
    return current


def plan_sequences(
    tasks: dict[str, list[str]], reps: int, rng: np.random.Generator
) -> list[SequenceTrial]:
    """Every task ``reps`` times, shuffled, with a target zone for each step."""
    order = [name for name in tasks for _ in range(reps)]
    rng.shuffle(order)
    plan = []
    for index, name in enumerate(order):
        steps, current = [], NO_TARGET
        for intent in tasks[name]:
            current = step_target(intent, current, rng)
            zone = NO_TARGET if intent == "idle" else current
            steps.append(SequenceStep(intent=intent, target_zone=zone))
        plan.append(SequenceTrial(index=index, task=name, steps=tuple(steps)))
    return plan


def phase_at(elapsed_s: float, phases: list[tuple[str, float]]) -> tuple[int, str | None, float]:
    """Which phase of a timeline is running ``elapsed_s`` seconds after its start.

    Args:
        elapsed_s: Seconds since the timeline started.
        phases: e.g. ``[("ready", 1.5), ("active", 3.0), ("rest", 1.0)]``.

    Returns:
        ``(phase_index, phase_name, seconds_left_in_phase)``, or
        ``(len(phases), None, 0.0)`` once the whole timeline is over.
    """
    start = 0.0
    for index, (name, duration) in enumerate(phases):
        if elapsed_s < start + duration:
            return index, name, start + duration - elapsed_s
        start += duration
    return len(phases), None, 0.0


def zone_center(zone: int, rows: int, cols: int) -> tuple[float, float]:
    """Center of a zone in normalized screen coordinates (0..1, 0..1)."""
    row, column = divmod(zone, cols)
    return (column + 0.5) / cols, (row + 0.5) / rows

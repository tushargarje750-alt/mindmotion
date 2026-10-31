"""Run a list of timed items (trials or sequence tasks) with pause / redo / quit.

Shared by the prompted recorder and the sequence tasks app. Each item is
a fixed timeline of phases (e.g. ready -> active -> rest). For every
camera frame we work out the current phase, store the frame with its
labels, draw the screen, and check the keys:

* SPACE - pause. The current item is thrown away and restarts after the pause.
* R     - redo. The current AND the previous item are thrown away, and the
          previous one is recorded again (use it right after a bad trial).
* Q     - quit. Completed items are kept and saved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.collection.planning import phase_at
from src.collection.recording import RecordingBuffer
from src.collection.screen import KEY_SPACE, QUIT_KEYS, REDO_KEYS, CollectionScreen

DONE, PAUSED, REDO, QUIT = "done", "paused", "redo", "quit"


@dataclass(frozen=True)
class FrameLabel:
    """Labels stored with every frame of one phase."""

    phase: str          # ready / active / rest
    intent: str
    target_zone: int
    step: int = -1
    task: str = ""


@dataclass
class TimedItem:
    """One trial or sequence task, ready to run.

    ``phases``: list of (phase name, seconds).
    ``label``: phase index -> labels to store with those frames.
    ``draw``: (canvas, phase index, seconds left, fraction of phase done) -> None.
    """

    trial: int
    phases: list[tuple[str, float]]
    label: Callable[[int], FrameLabel]
    draw: Callable[[np.ndarray, int, float, float], None]


def run_item(screen: CollectionScreen, buffer: RecordingBuffer, item: TimedItem) -> str:
    """Record one item from start to end. Returns DONE, PAUSED, REDO or QUIT."""
    start_ms = None
    while True:
        frame = screen.capture()
        start_ms = frame.timestamp_ms if start_ms is None else start_ms
        elapsed = (frame.timestamp_ms - start_ms) / 1000.0
        index, name, seconds_left = phase_at(elapsed, item.phases)
        if name is None:
            return DONE

        label = item.label(index)
        buffer.add(frame, item.trial, label.phase, label.intent, label.target_zone, label.step, label.task)

        duration = item.phases[index][1]
        canvas = screen.blank()
        screen.current_target = None
        item.draw(canvas, index, seconds_left, 1.0 - seconds_left / duration)
        screen.preview(canvas)
        key = screen.show(canvas)

        if key in QUIT_KEYS:
            return QUIT
        if key == KEY_SPACE:
            return PAUSED
        if key in REDO_KEYS:
            return REDO


def run_plan(screen: CollectionScreen, buffer: RecordingBuffer, items: list[TimedItem]) -> bool:
    """Run all items in order, handling pause / redo / quit.

    Returns True if every item was completed, False if the participant quit.
    """
    position = 0
    while position < len(items):
        item = items[position]
        outcome = run_item(screen, buffer, item)

        if outcome == DONE:
            position += 1
        elif outcome == QUIT:
            buffer.drop_trial(item.trial)          # an unfinished item is never kept
            return False
        elif outcome == PAUSED:
            buffer.drop_trial(item.trial)
            key = screen.wait_for_key(
                ["Paused", "SPACE = continue (this one restarts)", "Q = quit and save"],
                accepted={KEY_SPACE} | QUIT_KEYS,
            )
            if key in QUIT_KEYS:
                return False
        elif outcome == REDO:
            buffer.drop_trial(item.trial)
            if position > 0:
                position -= 1
                buffer.drop_trial(items[position].trial)
    return True

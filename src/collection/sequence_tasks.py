"""Record scripted multi-step tasks for next-action prediction (Phase 7).

Single-intent trials teach the classifier what each intent LOOKS like.
Next-action prediction needs something else: realistic *sequences*, such
as "move to a button, click it, then rest". Each task is a fixed list of
steps (see ``sequence_tasks`` in config.yaml) performed continuously:

    ready (shows the whole task)  ->  step 1  ->  step 2  -> ...  ->  rest

Every step lasts ``sequence_step_seconds``. The screen shows the current
step in large letters, the NEXT step in small letters, and the target
circle for the current step. Showing what comes next is deliberate:
people naturally look at the next target before their hand gets there,
and Phase 7 tests whether that early gaze shift predicts the next action.

Each frame is stored with the task name and step number, so the exact
action sequence and its timing are known.

Run::

    python -m src.collection.sequence_tasks --participant P01
    python -m src.collection.sequence_tasks --participant P01 --reps 1   # short test
Keys: SPACE pause, R redo last task, Q quit and save.
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Any

import numpy as np

from src.calibration.gaze_calibration import open_screen
from src.collection.planning import SequenceTrial, plan_sequences
from src.collection.prompted_recorder import (
    ask_participant_and_glasses,
    common_arguments,
    ensure_calibration,
)
from src.collection.recording import RecordingBuffer, frame_rate_report, next_session_id
from src.collection.runner import FrameLabel, TimedItem, run_plan
from src.collection.screen import BLUE, GREEN, GREY, KEY_SPACE, QUIT_KEYS, WHITE, CollectionScreen


def pretty(intent: str) -> str:
    return intent.replace("_", " ")


def sequence_phases(sequence: SequenceTrial, collection: dict[str, Any]) -> list[tuple[str, float]]:
    """ready, one 'active' phase per step, rest."""
    steps = [("active", collection["sequence_step_seconds"])] * len(sequence.steps)
    return [("ready", collection["ready_seconds"]), *steps, ("rest", collection["rest_seconds"])]


def make_sequence_item(
    screen: CollectionScreen, sequence: SequenceTrial, total: int, config: dict[str, Any]
) -> TimedItem:
    phases = sequence_phases(sequence, config["collection"])
    n_steps = len(sequence.steps)
    overview = "  ->  ".join(pretty(step.intent) for step in sequence.steps)

    def step_of(phase_index: int) -> int:
        """Phase 0 is ready, phases 1..n are steps 0..n-1, the last is rest."""
        return phase_index - 1

    def label(phase_index: int) -> FrameLabel:
        name = phases[phase_index][0]
        if name == "active":
            step = sequence.steps[step_of(phase_index)]
            return FrameLabel("active", step.intent, step.target_zone, step_of(phase_index), sequence.task)
        # ready/rest frames keep the first/last intent but are never labeled for training
        edge = sequence.steps[0] if name == "ready" else sequence.steps[-1]
        return FrameLabel(name, edge.intent, edge.target_zone, -1, sequence.task)

    def draw(canvas: np.ndarray, phase_index: int, seconds_left: float, fraction: float) -> None:
        name = phases[phase_index][0]
        screen.text(canvas, f"Task {sequence.index + 1} / {total}", 0.04, 0.6, GREY)
        if name == "ready":
            screen.text(canvas, "Next task:", 0.3, 0.9, GREY)
            screen.text(canvas, overview, 0.4, 1.0, WHITE)
            screen.text(canvas, f"Starts in {math.ceil(seconds_left)}", 0.55, 0.9, BLUE)
            first = sequence.steps[0]
            if first.target_zone >= 0:
                screen.target(canvas, first.target_zone, BLUE, filled=False)
            return
        if name == "rest":
            screen.text(canvas, "Relax", 0.5, 1.5, GREY)
            return

        index = step_of(phase_index)
        step = sequence.steps[index]
        if step.target_zone >= 0:
            screen.target(canvas, step.target_zone, GREEN, filled=True)
        screen.text(canvas, config["instructions"][step.intent], 0.12, 1.0, GREEN)
        screen.text(canvas, f"step {index + 1} / {n_steps}", 0.19, 0.6, GREY)
        if index + 1 < n_steps:
            screen.text(canvas, f"next: {pretty(sequence.steps[index + 1].intent)}", 0.25, 0.7, GREY)
        screen.progress(canvas, fraction)

    return TimedItem(trial=sequence.index, phases=phases, label=label, draw=draw)


def record_sequences(
    screen: CollectionScreen, config: dict[str, Any], buffer: RecordingBuffer,
    reps: int, rng: np.random.Generator,
) -> bool:
    plan = plan_sequences(config["sequence_tasks"], reps, rng)
    seconds = sum(sum(d for _, d in sequence_phases(s, config["collection"])) for s in plan)
    key = screen.wait_for_key(
        [
            f"Sequence tasks: {len(plan)} tasks (about {seconds / 60:.0f} minutes)",
            "Do each step when its instruction turns GREEN; flow smoothly into the next.",
            "SPACE = pause    R = redo last task    Q = quit and save",
            "Press SPACE to start.",
        ],
        accepted={KEY_SPACE} | QUIT_KEYS,
    )
    if key in QUIT_KEYS:
        return False
    items = [make_sequence_item(screen, sequence, len(plan), config) for sequence in plan]
    return run_plan(screen, buffer, items)


def main() -> int:
    from src.config import load_config, project_path

    parser = argparse.ArgumentParser(description="Record scripted multi-step tasks for next-action prediction.")
    common_arguments(parser)
    parser.add_argument("--reps", type=int, default=None, help="Repetitions of each task (default: collection.sequence_reps).")
    args = parser.parse_args()

    config = load_config(args.config)
    answers = ask_participant_and_glasses(args)
    if answers is None:
        return 1
    participant, glasses = answers
    raw_dir = project_path(config["paths"]["raw_data"])
    calibration_dir = project_path(config["paths"]["calibration"])
    session = args.session or next_session_id(raw_dir, participant)
    reps = args.reps or config["collection"]["sequence_reps"]
    buffer = RecordingBuffer(participant, session, "sequence", glasses)

    screen, landmarker = open_screen(config, args.camera, args.windowed, "Sequence tasks")
    try:
        if not ensure_calibration(screen, config, participant, calibration_dir):
            print("Calibration cancelled; nothing recorded.")
            return 1
        completed = record_sequences(screen, config, buffer, reps, np.random.default_rng())
    finally:
        screen.close()
        landmarker.close()
        path = buffer.save(raw_dir)

    if path is None:
        print("No tasks were completed; nothing saved.")
        return 1
    status = "complete" if completed else "stopped early"
    print(f"Session {session} {status}: {len(buffer.completed_trials())} tasks, "
          f"{len(buffer)} frames saved to {path}")
    print(frame_rate_report(buffer.rows(), config["collection"]["min_ok_fps"]))
    print("Next: python -m src.dataset.build_dataset")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Record labeled single-intent trials: the screen tells the participant what to do.

Each trial:  "get ready" countdown  ->  ACTIVE (recorded and labeled)  ->  rest

* A target circle appears in a random zone (not for ``idle``).
* During *ready* the circle is an outline and the instruction is shown.
* During *active* the circle turns green: perform the intent now.
* During *rest* relax; nothing from this phase is used for training.

Raw landmarks of every frame (all phases) are saved to
``data/raw/<participant>_<session>_<date-time>.parquet``. Feature
extraction happens later in ``build_dataset.py``, so features can be
improved without recording again.

If the participant has no gaze calibration yet, calibration runs first.

Run::

    python -m src.collection.prompted_recorder --participant P01
    python -m src.collection.prompted_recorder --participant P01 --reps 2   # short test
Keys during recording: SPACE pause, R redo last trial, Q quit and save.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from src.calibration.gaze_calibration import (
    open_screen,
    print_report,
    run_calibration,
    save_calibration_with_report,
)
from src.collection.planning import Trial, plan_trials
from src.collection.recording import (
    RecordingBuffer, frame_rate_report, is_valid_participant_id, next_session_id,
)
from src.collection.runner import FrameLabel, TimedItem, run_plan
from src.collection.screen import BLUE, GREEN, GREY, KEY_SPACE, QUIT_KEYS, WHITE, CollectionScreen


def trial_phases(collection: dict[str, Any]) -> list[tuple[str, float]]:
    return [
        ("ready", collection["ready_seconds"]),
        ("active", collection["active_seconds"]),
        ("rest", collection["rest_seconds"]),
    ]


def make_trial_item(
    screen: CollectionScreen, trial: Trial, total: int, config: dict[str, Any]
) -> TimedItem:
    """Turn a planned trial into a TimedItem with labels and drawing."""
    phases = trial_phases(config["collection"])
    instruction = config["instructions"][trial.intent]

    def label(phase_index: int) -> FrameLabel:
        return FrameLabel(phase=phases[phase_index][0], intent=trial.intent, target_zone=trial.target_zone)

    def draw(canvas: np.ndarray, phase_index: int, seconds_left: float, fraction: float) -> None:
        phase = phases[phase_index][0]
        screen.text(canvas, f"Trial {trial.index + 1} / {total}", 0.04, 0.6, GREY)
        if phase == "rest":
            screen.text(canvas, "Relax", 0.5, 1.5, GREY)
            return
        if trial.target_zone >= 0:
            screen.target(canvas, trial.target_zone, GREEN if phase == "active" else BLUE, filled=phase == "active")
        if phase == "ready":
            screen.text(canvas, instruction, 0.12, 1.0, WHITE)
            screen.text(canvas, f"Get ready... {math.ceil(seconds_left)}", 0.2, 0.9, BLUE)
        else:
            screen.text(canvas, instruction, 0.12, 1.0, GREEN)
            screen.progress(canvas, fraction)

    return TimedItem(trial=trial.index, phases=phases, label=label, draw=draw)


def record_trials(
    screen: CollectionScreen, config: dict[str, Any], buffer: RecordingBuffer,
    reps: int, rng: np.random.Generator, intents: list[str] | None = None,
) -> bool:
    """Show the intro, then run all trials. Returns True if completed.

    ``intents`` limits the session to some intents (e.g. extra examples of
    gestures that get confused with each other). Record SEVERAL intents
    together, never just one: if all extra examples of one intent come from
    a separate session, the model can learn that session's lighting or
    posture as a shortcut for that intent.
    """
    trials = plan_trials(intents or config["intents"], reps, rng)
    collection = config["collection"]
    seconds = sum(duration for _, duration in trial_phases(collection)) * len(trials)
    key = screen.wait_for_key(
        [
            f"Recording: {len(trials)} trials (about {seconds / 60:.0f} minutes)",
            "Read the instruction, wait for the circle to turn GREEN, then act.",
            "SPACE = pause    R = redo last trial    Q = quit and save",
            "Press SPACE to start.",
        ],
        accepted={KEY_SPACE} | QUIT_KEYS,
    )
    if key in QUIT_KEYS:
        return False
    items = [make_trial_item(screen, trial, len(trials), config) for trial in trials]
    return run_plan(screen, buffer, items)


def ensure_calibration(
    screen: CollectionScreen, config: dict[str, Any], participant: str, calibration_dir: Path
) -> bool:
    """Run calibration first if this participant has none. Returns False if cancelled."""
    if (calibration_dir / f"{participant}.joblib").exists():
        return True
    print(f"No calibration found for {participant}: running calibration first.")
    result = run_calibration(screen, config, np.random.default_rng())
    if result is None:
        return False
    model, report = result
    path = save_calibration_with_report(model, report, calibration_dir, participant)
    print_report(report)
    print(f"Saved calibration to {path}")
    return True


def ask_participant_and_glasses(args: argparse.Namespace) -> tuple[str, bool] | None:
    """Participant id and glasses from the command line, or asked interactively."""
    participant = args.participant or input("Participant id (e.g. P01): ").strip()
    if not is_valid_participant_id(participant):
        print("Participant id must be 1-12 letters/digits, e.g. P01.")
        return None
    glasses = args.glasses
    while glasses not in ("yes", "no"):
        glasses = input("Wearing glasses? (yes/no): ").strip().lower()
    return participant, glasses == "yes"


def common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--participant", default=None, help="Participant id, e.g. P01.")
    parser.add_argument("--glasses", choices=["yes", "no"], default=None, help="Is the participant wearing glasses?")
    parser.add_argument("--session", default=None, help="Session id (default: next free S1, S2, ...).")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--camera", type=int, default=None, help="Camera index (default: from config).")
    parser.add_argument("--windowed", action="store_true", help="Use a normal window instead of fullscreen.")


def main() -> int:
    from src.config import load_config, project_path

    parser = argparse.ArgumentParser(description="Record screen-prompted, labeled single-intent trials.")
    common_arguments(parser)
    parser.add_argument("--reps", type=int, default=None, help="Trials per intent (default: collection.reps_per_intent).")
    parser.add_argument("--intents", nargs="+", default=None,
                        help="Record only these intents (an extra session for confusable gestures), "
                             "e.g. --intents left_click right_click drag. Use at least 2.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.intents is not None:
        unknown = [intent for intent in args.intents if intent not in config["intents"]]
        if unknown:
            parser.error(f"Unknown intents {unknown}; choose from {config['intents']}.")
        if len(set(args.intents)) < 2:
            parser.error("Record at least 2 intents together (one intent alone lets the model "
                         "learn the session instead of the gesture).")
    answers = ask_participant_and_glasses(args)
    if answers is None:
        return 1
    participant, glasses = answers
    raw_dir = project_path(config["paths"]["raw_data"])
    calibration_dir = project_path(config["paths"]["calibration"])
    session = args.session or next_session_id(raw_dir, participant)
    reps = args.reps or config["collection"]["reps_per_intent"]
    buffer = RecordingBuffer(participant, session, "trials", glasses)

    screen, landmarker = open_screen(config, args.camera, args.windowed, "Recording")
    try:
        if not ensure_calibration(screen, config, participant, calibration_dir):
            print("Calibration cancelled; nothing recorded.")
            return 1
        completed = record_trials(screen, config, buffer, reps, np.random.default_rng(), args.intents)
    finally:
        screen.close()
        landmarker.close()
        path = buffer.save(raw_dir)

    trials_done = len(buffer.completed_trials())
    if path is None:
        print("No trials were completed; nothing saved.")
        return 1
    status = "complete" if completed else "stopped early"
    print(f"Session {session} {status}: {trials_done} trials, {len(buffer)} frames saved to {path}")
    print(frame_rate_report(buffer.rows(), config["collection"]["min_ok_fps"]))
    print("Next: python -m src.dataset.build_dataset")
    return 0


if __name__ == "__main__":
    sys.exit(main())

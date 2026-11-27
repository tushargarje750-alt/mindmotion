"""Make the README demo from a recorded session: no webcam and no window.

Background
----------
``python -m src.demo.live_demo --replay <session>`` plays a recording through
the same pipeline as the webcam demo. This script does the same without
opening a window, keeps the part between ``--start`` and ``--end`` and saves
it as an MP4 and/or a GIF. Replays have no camera image, so the video shows
only the hand and face landmarks, never the person's face.

It also prints two scores for the WHOLE session:

* **Frame agreement**: share of active frames where the shown intent equals
  the true one, first second of each step excluded. This is the number
  ``live_demo --replay`` prints.
* **Steps shown**: share of steps (prompted trials, or steps of a sequence
  task) whose intent was shown at least once while the step lasted, and
  within one second after it. The display needs time to switch (1-second
  window + majority vote over the last 5 predictions), so frame agreement
  is low even when every step is recognized, just late.

Which session to use: ``train_demo`` trains the intent model on prompted
trials only, so a sequence-task session is one the intent model never saw.

Run from the project folder::

    python -m scripts.make_replay_demo --replay data/raw/P01_S2_<date>.parquet \\
        --start 11.3 --end 25.3 --gif docs/demo/mindmotion-replay.gif
    python -m scripts.make_replay_demo --replay data/raw/P01_S2_<date>.parquet \\
        --start 11.3 --end 100 --mp4 docs/demo/mindmotion-replay.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image  # installed with matplotlib

from src.calibration.gaze_mapping import load_calibration
from src.config import load_config, project_path
from src.demo.live_demo import DemoApp, ReplayStream, replay_agreement

VIDEO_FPS = 30.0       # the recordings' nominal frame rate
GIF_COLORS = 128       # one shared palette for all GIF frames (the overlay uses few colors)


def steps_shown(history: list[tuple[float, str | None, str | None]], after_ms: float) -> tuple[int, int]:
    """Count steps whose intent was displayed during the step or up to ``after_ms`` later.

    ``history`` holds (timestamp in ms, true intent, displayed intent) per frame.
    A step is a run of frames with the same true intent; phases between steps
    are written in brackets, e.g. "(rest)", and are not steps.
    """
    steps: list[tuple[str, float, float]] = []   # (intent, start ms, end ms)
    previous = None
    for time_ms, truth, _ in history:
        if truth is not None and not truth.startswith("("):
            if truth == previous:
                steps[-1] = (truth, steps[-1][1], time_ms)   # the same step goes on
            else:
                steps.append((truth, time_ms, time_ms))      # the true intent changed: a new step
        previous = truth
    shown = 0
    for intent, start, end in steps:
        if any(start <= t <= end + after_ms and displayed == intent for t, _, displayed in history):
            shown += 1
    return shown, len(steps)


def save_gif(frames: list[np.ndarray], path: Path, fps: float) -> None:
    """Save BGR frames as a looping GIF with one shared palette (no flicker between frames)."""
    images = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) for frame in frames]
    sample = np.vstack([np.asarray(image) for image in images[:: max(1, len(images) // 12)]])
    palette = Image.fromarray(sample).quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT)
    quantized = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    quantized[0].save(path, save_all=True, append_images=quantized[1:],
                      duration=round(1000 / fps), loop=0)


def open_mp4(path: Path, size: tuple[int, int]) -> cv2.VideoWriter:
    """H.264 (plays in browsers and on GitHub) if this OpenCV build has it, else mp4v."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), VIDEO_FPS, size)
        if writer.isOpened():
            if codec == "mp4v":
                print("H.264 is not available: the MP4 uses mp4v. Convert it with ffmpeg "
                      "(docs/demo/RECORDING.md) before uploading it to GitHub.")
            return writer
    raise RuntimeError(f"Could not open a video writer for {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", required=True, help="Raw recording (data/raw/<...>.parquet).")
    parser.add_argument("--start", type=float, default=0.0, help="Clip start, seconds from the session start.")
    parser.add_argument("--end", type=float, default=None, help="Clip end in seconds (default: session end).")
    parser.add_argument("--gif", default=None, help="Save the clip as a GIF here.")
    parser.add_argument("--mp4", default=None, help="Save the clip as an MP4 here.")
    parser.add_argument("--gif-width", type=int, default=1000, help="GIF width in pixels.")
    parser.add_argument("--gif-fps", type=float, default=10.0, help="GIF frames per second.")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    args = parser.parse_args(argv)
    if args.gif and (args.end is None or args.end - args.start > 30):
        print("A GIF needs --end, at most 30 s after --start: longer GIFs get too large. Use --mp4.")
        return 1

    config = load_config(args.config)
    model_path = project_path(config["demo"]["model_path"])
    if not model_path.exists():
        print(f"Demo model not found: {model_path}. Train it first: python -m src.demo.train_demo")
        return 1
    bundle = joblib.load(model_path)
    stream = ReplayStream(Path(args.replay), pace=False)
    calibration = load_calibration(project_path(config["paths"]["calibration"]), stream.participant)
    app = DemoApp(bundle, config, "all", calibration, None)

    demo = config["demo"]
    size = (int(demo["display_height"] * 16 / 9) + demo["panel_width"], demo["display_height"])
    writer = open_mp4(Path(args.mp4), size) if args.mp4 else None
    gif_frames: list[np.ndarray] = []
    gif_height = round(size[1] * args.gif_width / size[0])
    history: list[tuple[float, str | None, str | None]] = []

    # Recordings have a variable frame rate (MediaPipe slows down while it searches
    # for a lost hand). The output uses fixed time steps, repeating the latest canvas,
    # so the clip plays at real speed.
    gif_every = max(1, round(VIDEO_FPS / args.gif_fps))   # every n-th video frame goes into the GIF
    first_ms: float | None = None
    tick = 0                                               # output video frame number
    previous: np.ndarray | None = None
    while (item := stream.next()) is not None:
        image, landmarks, truth = item
        canvas, state = app.step(image, landmarks, truth)
        history.append((landmarks.timestamp_ms, truth, state.displayed))
        first_ms = landmarks.timestamp_ms if first_ms is None else first_ms
        now_s = (landmarks.timestamp_ms - first_ms) / 1000.0
        if previous is not None:
            while tick / VIDEO_FPS <= now_s:
                clip_s = tick / VIDEO_FPS
                inside = clip_s >= args.start and (args.end is None or clip_s <= args.end)
                if inside and writer is not None:
                    writer.write(previous)
                if inside and args.gif and tick % gif_every == 0:
                    gif_frames.append(cv2.resize(previous, (args.gif_width, gif_height),
                                                 interpolation=cv2.INTER_AREA))
                tick += 1
        previous = canvas

    if writer is not None:
        writer.release()
        print(f"Saved {args.mp4}")
    if args.gif:
        if not gif_frames:
            print("No frames between --start and --end: no GIF written.")
            return 1
        gif_fps = VIDEO_FPS / gif_every
        save_gif(gif_frames, Path(args.gif), gif_fps)
        print(f"Saved {args.gif} ({len(gif_frames)} frames, {len(gif_frames) / gif_fps:.1f} s)")

    agreement = replay_agreement([(truth, shown) for _, truth, shown in history])
    during, total = steps_shown(history, 0)
    within, _ = steps_shown(history, 1000)
    print(f"Whole session ({(history[-1][0] - history[0][0]) / 1000:.0f} s, {total} steps):")
    if agreement is not None:
        print(f"  frame agreement: {agreement:.0%} of active frames (first second of each step excluded)")
    if total:
        print(f"  steps shown during the step: {during}/{total} ({during / total:.0%}); "
              f"by one second after it: {within}/{total} ({within / total:.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

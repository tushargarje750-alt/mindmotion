"""Download the pre-trained MediaPipe models into ``models/mediapipe/``.

Background
----------
We do NOT train our own hand or face detectors. Google's MediaPipe provides
pre-trained neural networks ("landmarkers") that find:

* 21 points on a hand (wrist, knuckles, finger joints, fingertips), and
* 478 points on a face (including 10 iris points), plus 52 expression
  scores ("blendshapes") and a head-pose matrix.

These points are our *raw measurements*. Our own pattern recognition work
starts afterwards: turning points into features and classifying intents.

Run::

    python -m scripts.download_models          # download missing models
    python -m scripts.download_models --force  # re-download everything
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from src.config import load_config, mediapipe_model_path


def download_file(url: str, destination: Path) -> int:
    """Download ``url`` to ``destination`` safely and return the size in bytes.

    The file is first written to a temporary ``.part`` file and only renamed
    when the download finished. A broken download therefore never leaves a
    half-written model behind that would crash the landmarker later.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")

    with urllib.request.urlopen(url) as response, temporary.open("wb") as out_file:
        while True:
            chunk = response.read(1024 * 1024)  # read 1 MB at a time
            if not chunk:
                break
            out_file.write(chunk)

    size = temporary.stat().st_size
    if size == 0:
        temporary.unlink()
        raise RuntimeError(f"Downloaded file from {url} is empty.")

    temporary.replace(destination)
    return size


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download MediaPipe hand and face landmarker models."
    )
    parser.add_argument(
        "--config", default=None, help="Path to config.yaml (default: project root)."
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download even if the file exists."
    )
    args = parser.parse_args()

    config = load_config(args.config)
    failures = 0

    for modality, model_info in config["mediapipe_models"].items():
        destination = mediapipe_model_path(config, modality)

        if destination.exists() and not args.force:
            print(f"[skip] {modality}: already present at {destination}")
            continue

        print(f"[get ] {modality}: {model_info['url']}")
        try:
            size = download_file(model_info["url"], destination)
        except Exception as error:  # show a friendly message instead of a crash
            failures += 1
            print(f"[FAIL] {modality}: {error}")
            print("       Check your internet connection, or download the file in a")
            print(f"       browser and save it as: {destination}")
            continue

        print(f"[ ok ] {modality}: saved {size / 1e6:.1f} MB to {destination}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

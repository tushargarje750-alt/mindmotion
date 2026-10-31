"""Raw recordings -> feature tables, ready for training.

The pipeline
------------
::

    raw session files (one row per frame, landmarks)
            |  extract_frame_features()        [Phase 2]
            v
    frame table   (one row per frame, ~159 features)   -> frame_features.parquet
            |  session_windows()               [Phase 3]
            v
    window table  (one row per ~1 s window, ~790 features + label)
                                                       -> window_features.parquet

The frame table is kept because next-action prediction (Phase 7) needs to
cut its own windows at specific moments. The window table is what the
intent classifiers (Phase 5) train on.

Each participant's gaze calibration is loaded (if it exists) so gaze
features include the estimated screen point and zone.

Run::

    python -m src.dataset.build_dataset --synthetic   # fake data in data/synthetic
    python -m src.dataset.build_dataset               # real data in data/raw
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.calibration.gaze_mapping import load_calibration
from src.config import load_config, project_path
from src.dataset.raw_format import META_COLUMNS, list_sessions, load_session, raw_row_to_frame
from src.features.frame_features import extract_frame_features, frame_feature_names
from src.features.window_features import session_windows

FRAME_TABLE_NAME = "frame_features.parquet"
WINDOW_TABLE_NAME = "window_features.parquet"


def session_frame_features(
    raw: pd.DataFrame, config: dict[str, Any], calibration=None
) -> pd.DataFrame:
    """Per-frame features for one raw session, with its meta columns kept in front."""
    meta_columns = [column for column in META_COLUMNS if column in raw.columns]
    feature_rows = []
    for row in raw.to_dict("records"):
        frame = raw_row_to_frame(row)
        feature_rows.append(extract_frame_features(frame, config, calibration))

    features = pd.DataFrame(feature_rows, columns=frame_feature_names())
    return pd.concat([raw[meta_columns].reset_index(drop=True), features], axis=1)


def build(
    raw_dir: Path, calibration_dir: Path, out_dir: Path, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process every session in ``raw_dir`` and write both tables to ``out_dir``."""
    sessions = list_sessions(raw_dir)
    if not sessions:
        raise FileNotFoundError(f"No .parquet recordings found in {raw_dir}")

    frame_tables, window_tables = [], []
    calibrations: dict[str, Any] = {}
    for path in sessions:
        started = time.perf_counter()
        raw = load_session(path)
        participant = str(raw["meta_participant"].iloc[0])
        if participant not in calibrations:
            calibrations[participant] = load_calibration(calibration_dir, participant)

        frames = session_frame_features(raw, config, calibrations[participant])
        windows = session_windows(frames, config["windows"])
        frame_tables.append(frames)
        window_tables.append(windows)

        calibrated = "calibrated" if calibrations[participant] is not None else "NO calibration"
        print(f"  {path.name}: {len(frames)} frames -> {len(windows)} labeled windows "
              f"({calibrated}, {time.perf_counter() - started:.1f}s)")

    frame_table = pd.concat(frame_tables, ignore_index=True)
    window_table = pd.concat(window_tables, ignore_index=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    frame_table.to_parquet(out_dir / FRAME_TABLE_NAME, index=False)
    window_table.to_parquet(out_dir / WINDOW_TABLE_NAME, index=False)
    return frame_table, window_table


def print_summary(window_table: pd.DataFrame) -> None:
    """Show how many labeled windows each participant has per intent.

    Look for empty or very small cells: an intent with few windows will be
    hard to learn and its scores will be unreliable.
    """
    for session_type, part in window_table.groupby("meta_session_type"):
        print(f"\nLabeled windows ({session_type} sessions), participants x intents:")
        counts = pd.crosstab(part["meta_participant"], part["meta_intent"], margins=True)
        print(counts.to_string())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build per-frame and per-window feature tables from raw recordings."
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Use the synthetic data folders (synthetic.output_root) instead of real data.",
    )
    parser.add_argument("--raw-dir", default=None, help="Folder with raw session .parquet files.")
    parser.add_argument("--calibration-dir", default=None, help="Folder with <participant>.joblib calibrations.")
    parser.add_argument("--out-dir", default=None, help="Where to write the feature tables.")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = config["paths"]
    if args.synthetic:
        root = project_path(config["synthetic"]["output_root"])
        defaults = (root / "raw", root / "calibration", root / "processed")
    else:
        defaults = (
            project_path(paths["raw_data"]),
            project_path(paths["calibration"]),
            project_path(paths["processed_data"]),
        )
    raw_dir = Path(args.raw_dir) if args.raw_dir else defaults[0]
    calibration_dir = Path(args.calibration_dir) if args.calibration_dir else defaults[1]
    out_dir = Path(args.out_dir) if args.out_dir else defaults[2]

    print(f"Reading recordings from {raw_dir}")
    try:
        frame_table, window_table = build(raw_dir, calibration_dir, out_dir, config)
    except FileNotFoundError as error:
        print(f"Error: {error}")
        if not args.synthetic:
            print("Tip: to test with fake data, run  python -m src.dataset.synthetic  and then")
            print("     python -m src.dataset.build_dataset --synthetic")
        return 1

    n_features = len([c for c in window_table.columns if not c.startswith("meta_")])
    print(f"\nFrame table : {len(frame_table)} rows -> {out_dir / FRAME_TABLE_NAME}")
    print(f"Window table: {len(window_table)} rows x {n_features} features -> {out_dir / WINDOW_TABLE_NAME}")
    print_summary(window_table)
    return 0


if __name__ == "__main__":
    sys.exit(main())

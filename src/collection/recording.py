"""Collect recorded frames in memory and save them as one raw session file.

Redo support: every row remembers which trial it belongs to, so a bad
trial can be thrown away (R key) and recorded again. When saving, frame
numbers are renumbered 0, 1, 2, ... so the file has no gaps.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.capture.landmarker import FrameLandmarks
from src.dataset.raw_format import frame_to_raw_columns, list_sessions, save_session


class RecordingBuffer:
    """All frames of one session, grouped by trial."""

    def __init__(self, participant: str, session: str, session_type: str, glasses: bool) -> None:
        self.base_meta = {
            "meta_participant": participant,
            "meta_session": session,
            "meta_session_type": session_type,
            "meta_glasses": glasses,
            "meta_synthetic": False,
        }
        self._rows: list[dict[str, Any]] = []

    def add(
        self, frame: FrameLandmarks, trial: int, phase: str, intent: str,
        target_zone: int, step: int = -1, task: str = "",
    ) -> None:
        """Store one frame with its labels."""
        self._rows.append({
            **self.base_meta,
            "meta_trial": trial,
            "meta_step": step,
            "meta_task": task,
            "meta_frame": len(self._rows),
            "meta_timestamp_ms": frame.timestamp_ms,
            "meta_phase": phase,
            "meta_intent": intent,
            "meta_target_zone": target_zone,
            "meta_image_width": frame.image_width,
            "meta_image_height": frame.image_height,
            **frame_to_raw_columns(frame),
        })

    def drop_trial(self, trial: int) -> int:
        """Delete every frame of a trial (for redo). Returns how many were removed."""
        before = len(self._rows)
        self._rows = [row for row in self._rows if row["meta_trial"] != trial]
        return before - len(self._rows)

    def completed_trials(self) -> list[int]:
        return sorted({row["meta_trial"] for row in self._rows})

    def rows(self) -> list[dict[str, Any]]:
        """Rows in recording order with frame numbers renumbered 0, 1, 2, ..."""
        ordered = sorted(self._rows, key=lambda row: row["meta_timestamp_ms"])
        return [{**row, "meta_frame": index} for index, row in enumerate(ordered)]

    def __len__(self) -> int:
        return len(self._rows)

    def save(self, raw_dir: Path) -> Path | None:
        """Write ``<participant>_<session>_<date-time>.parquet``; ``None`` if empty."""
        if not self._rows:
            return None
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        participant = self.base_meta["meta_participant"]
        session = self.base_meta["meta_session"]
        return save_session(self.rows(), Path(raw_dir) / f"{participant}_{session}_{stamp}.parquet")


def active_frame_rates(rows: list[dict[str, Any]]) -> list[float]:
    """Frames per second during the 'active' part of each trial (or sequence step)."""
    segments: dict[tuple[int, int], list[int]] = {}
    for row in rows:
        if row["meta_phase"] == "active":
            segments.setdefault((row["meta_trial"], row["meta_step"]), []).append(row["meta_timestamp_ms"])
    rates = []
    for timestamps in segments.values():
        if len(timestamps) >= 2 and max(timestamps) > min(timestamps):
            rates.append((len(timestamps) - 1) / ((max(timestamps) - min(timestamps)) / 1000.0))
    return rates


def frame_rate_report(rows: list[dict[str, Any]], minimum_ok_fps: float) -> str:
    """One line about the camera rate, plus a warning if some trials were very slow.

    Features are time-based, so a lower rate is handled correctly, but very
    few frames per window make the features noisy.
    """
    rates = active_frame_rates(rows)
    if not rates:
        return "Camera rate: no active frames recorded."
    line = f"Camera rate during active phases: median {np.median(rates):.0f} FPS, slowest {min(rates):.0f} FPS."
    if min(rates) < minimum_ok_fps:
        line += (f"\nWarning: some trials ran below {minimum_ok_fps:.0f} FPS. Improve the lighting and keep"
                 " your whole hand in view (MediaPipe slows down when it loses the hand).")
    return line


def next_session_id(raw_dir: Path, participant: str) -> str:
    """'S1' for a participant's first session, 'S2' for the second, ..."""
    existing = [path for path in list_sessions(raw_dir) if path.name.startswith(f"{participant}_")]
    return f"S{len(existing) + 1}"


def is_valid_participant_id(text: str) -> bool:
    """Short letters/digits only (e.g. P01), because it becomes part of file names."""
    return 0 < len(text) <= 12 and text.isalnum()

"""The file format for raw recordings (one ``.parquet`` file per session).

Why store RAW landmarks instead of features?
--------------------------------------------
Recording people is slow and expensive; computing features is cheap. If we
stored only features, every improvement to feature engineering would mean
recording everyone again. Storing the raw landmarks lets us re-run feature
extraction at any time on the same recordings.

One row = one video frame. Columns:

* ``meta_*``  - who, when and what was asked (labels and bookkeeping)
* ``raw_hand`` - 63 numbers (21 points x 3), or empty when no hand
* ``raw_handedness`` - "Left" / "Right" / empty
* ``raw_face`` - 1434 numbers (478 points x 3), or empty when no face
* ``raw_face_matrix`` - 16 numbers (4x4 head-pose matrix), or empty
* ``raw_bs_<name>`` - 51 blendshape scores (0 when no face)

Parquet is a compact, typed table format that pandas reads and writes
quickly (needs the ``pyarrow`` package).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.capture.landmarker import FrameLandmarks
from src.features.face_features import BLENDSHAPE_NAMES

# Metadata columns every raw recording has, with their meaning.
META_COLUMNS: dict[str, str] = {
    "meta_participant": "participant id, e.g. 'P01'",
    "meta_session": "session id, e.g. 'S1'",
    "meta_session_type": "'trials' (single intents) or 'sequence' (scripted tasks)",
    "meta_trial": "trial number (for sequences: one repetition of a task)",
    "meta_step": "step number inside a sequence task (-1 for single trials)",
    "meta_task": "sequence task name ('' for single trials)",
    "meta_frame": "frame number inside the session (0, 1, 2, ...)",
    "meta_timestamp_ms": "time of the frame in milliseconds",
    "meta_phase": "'ready', 'active' or 'rest' (only 'active' frames get labels)",
    "meta_intent": "the intent the participant was asked to perform",
    "meta_target_zone": "screen zone 0-8 of the on-screen target (-1 = none)",
    "meta_glasses": "True if the participant wore glasses",
    "meta_image_width": "camera frame width in pixels",
    "meta_image_height": "camera frame height in pixels",
    "meta_synthetic": "True for generated fake data",
}

BLENDSHAPE_COLUMNS = [f"raw_bs_{name}" for name in BLENDSHAPE_NAMES]

# Landmark lists are stored as 32-bit floats: MediaPipe itself only produces
# 32-bit precision, and it halves the file size compared with 64-bit.
LIST_COLUMNS = ["raw_hand", "raw_face", "raw_face_matrix"]


def frame_to_raw_columns(frame: FrameLandmarks) -> dict[str, Any]:
    """Flatten the landmark part of one frame into raw_* columns."""
    row: dict[str, Any] = {
        "raw_hand": None if frame.hand is None else frame.hand.reshape(-1).tolist(),
        "raw_handedness": frame.handedness,
        "raw_face": None if frame.face is None else frame.face.reshape(-1).tolist(),
        "raw_face_matrix": (
            None if frame.face_matrix is None else frame.face_matrix.reshape(-1).tolist()
        ),
    }
    for name, column in zip(BLENDSHAPE_NAMES, BLENDSHAPE_COLUMNS):
        row[column] = float(frame.blendshapes.get(name, 0.0))
    return row


def _is_missing(value: Any) -> bool:
    """True for None/NaN, i.e. 'nothing was detected in this frame'."""
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return False


def raw_row_to_frame(row: dict[str, Any]) -> FrameLandmarks:
    """Rebuild a :class:`FrameLandmarks` from one stored row (the reverse of saving)."""
    hand = None
    if not _is_missing(row["raw_hand"]):
        hand = np.asarray(row["raw_hand"], dtype=np.float32).reshape(21, 3)

    face = None
    if not _is_missing(row["raw_face"]):
        face = np.asarray(row["raw_face"], dtype=np.float32).reshape(-1, 3)

    face_matrix = None
    if not _is_missing(row["raw_face_matrix"]):
        face_matrix = np.asarray(row["raw_face_matrix"], dtype=np.float32).reshape(4, 4)

    blendshapes: dict[str, float] = {}
    if face is not None:
        for name, column in zip(BLENDSHAPE_NAMES, BLENDSHAPE_COLUMNS):
            blendshapes[name] = float(row[column])

    handedness = row["raw_handedness"]
    if _is_missing(handedness):
        handedness = None

    return FrameLandmarks(
        timestamp_ms=int(row["meta_timestamp_ms"]),
        image_width=int(row["meta_image_width"]),
        image_height=int(row["meta_image_height"]),
        hand=hand,
        handedness=handedness,
        face=face,
        blendshapes=blendshapes,
        face_matrix=face_matrix,
    )


def save_session(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write a list of row dicts (meta_* + raw_* columns) to a parquet file."""
    if not rows:
        raise ValueError("Refusing to save an empty session.")
    missing = [column for column in META_COLUMNS if column not in rows[0]]
    if missing:
        raise ValueError(f"Rows are missing metadata columns: {missing}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    table = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
    float_list = pa.list_(pa.float32())
    for column in LIST_COLUMNS:
        index = table.schema.get_field_index(column)
        table = table.set_column(index, column, table[column].cast(float_list))
    pq.write_table(table, path, compression="zstd")
    return path


def load_session(path: Path) -> pd.DataFrame:
    """Read one raw session file, sorted by frame number."""
    table = pd.read_parquet(path)
    return table.sort_values("meta_frame").reset_index(drop=True)


def list_sessions(raw_dir: Path) -> list[Path]:
    """All ``.parquet`` session files in a folder, sorted by name."""
    return sorted(Path(raw_dir).glob("*.parquet"))

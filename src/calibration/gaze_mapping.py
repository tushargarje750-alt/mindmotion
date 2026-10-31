"""The model that maps eye + head measurements to a point on the screen.

This is a small *regression* problem (predicting numbers, not classes):

    inputs  : gaze_h, gaze_v, head_yaw, head_pitch    (4 numbers)
    outputs : screen_x, screen_y                       (2 numbers, 0..1)

We use **polynomial regression**: ``PolynomialFeatures`` creates the
squares and products of the inputs (gaze_h^2, gaze_h * head_yaw, ...),
then ``Ridge`` fits a weighted sum of them. A straight-line (degree 1)
mapping cannot follow the slightly curved relationship between iris
position and screen position; degree 2 can. ``Ridge`` adds a penalty on
large weights so the model stays smooth with only 9 calibration points.

``StandardScaler`` first rescales every input to a similar range, because
head angles are in degrees (tens) while gaze ratios are around 0.5.

Phase 4 fits this per participant from a 9-dot calibration; the
synthetic generator (Phase 3) uses the same function on fake data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def build_gaze_mapping(poly_degree: int, ridge_alpha: float) -> Pipeline:
    """Create an untrained gaze -> screen regression model."""
    return make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=poly_degree, include_bias=False),
        Ridge(alpha=ridge_alpha),
    )


def fit_gaze_mapping(
    inputs: np.ndarray, screen_points: np.ndarray, settings: dict[str, Any]
) -> Pipeline:
    """Train the mapping.

    Args:
        inputs: Shape (n, 4): gaze_h, gaze_v, head_yaw, head_pitch per frame.
        screen_points: Shape (n, 2): where the participant was looking (0..1).
        settings: The ``calibration`` section of config.yaml.
    """
    model = build_gaze_mapping(settings["poly_degree"], settings["ridge_alpha"])
    model.fit(inputs, screen_points)
    return model


def save_calibration(model: Pipeline, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_calibration(calibration_dir: Path, participant: str) -> Pipeline | None:
    """Load ``<participant>.joblib`` from the folder, or ``None`` if it does not exist."""
    path = Path(calibration_dir) / f"{participant}.joblib"
    if not path.exists():
        return None
    return joblib.load(path)

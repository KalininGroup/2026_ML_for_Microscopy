# Author: William W. Hyatt II

"""Read the retraction curves and match up repeated annotations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .contact_model import N_POINTS


@dataclass
class Curves:
    """Keep each curve ID with its force and displacement measurements."""
    meta: pd.DataFrame
    force: np.ndarray
    x: np.ndarray


def read_csv(path, labeled=False):
    """Read the CSV and check that each curve has all 306 samples in retraction order."""
    path = Path(path)
    required = {"curve_id", "point_index", "x_nm", "force_nN"}
    if labeled:
        required.add("state")
    frame = pd.read_csv(path, float_precision="round_trip", usecols=lambda c: c in required or c == "pixel_index")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns {sorted(missing)}")
    if frame.empty or frame.isna().any().any():
        raise ValueError(f"{path.name} has missing values or no samples")
    frame.sort_values(["curve_id", "point_index"], inplace=True)
    groups = frame.groupby("curve_id", sort=False)
    if not groups.size().eq(N_POINTS).all():
        raise ValueError(f"{path.name} needs exactly {N_POINTS} samples per curve")
    if "pixel_index" in frame and groups.pixel_index.nunique().max() > 1:
        raise ValueError(f"{path.name} contains multiple pixels for a single curve")

    def matrix(column):
        """Arrange the values in this column into one row per curve."""
        return frame[column].to_numpy(dtype=float).reshape(-1, N_POINTS)

    if not np.all(matrix("point_index") == np.arange(1, N_POINTS + 1)):
        raise ValueError(f"{path.name} needs unique point_index values 1..{N_POINTS}")
    x, force = matrix("x_nm"), matrix("force_nN")
    if not np.isfinite(force).all() or not np.isfinite(x).all():
        raise ValueError(f"{path.name} has nonfinite data")
    if np.any(np.ptp(force, axis=1) == 0):
        raise ValueError(f"{path.name} has a flat force curve with no identifiable contact")
    if np.any(np.diff(x) > 1e-6) or np.any(x[:, 0] <= x[:, -1]):
        raise ValueError(f"{path.name} needs decreasing x_nm in retract order")
    ids = [col for col in ("curve_id", "pixel_index") if col in frame]
    meta = frame.iloc[::N_POINTS][ids].reset_index(drop=True)
    meta.insert(0, "source", path.name)
    if labeled:
        state = matrix("state")
        contact = (state == 1).argmax(axis=1)
        expected = np.sign(np.arange(N_POINTS) - contact[:, None]) + 1
        if not np.array_equal(state, expected):
            raise ValueError(f"{path.name} expects zeros, a single state=1 contact, then twos")
        meta["observed_point"] = contact + 1
    return Curves(meta, force, x)


@dataclass
class TrainingData:
    """Keep the unique curves, displacement grids and annotations together for training."""
    annotations: pd.DataFrame
    force: np.ndarray
    x: np.ndarray
    grid: np.ndarray
    target: np.ndarray


def load_training(directory):
    """Match identical force curves and give each annotation equal weight within a curve."""
    paths = sorted(Path(directory).rglob("annotated_retract_force_curves*.csv"))
    if not paths:
        raise FileNotFoundError(f"No annotated retract CSVs under {directory}")
    curves = [read_csv(p, labeled=True) for p in paths]
    meta = pd.concat([c.meta for c in curves], ignore_index=True)
    force = np.vstack([c.force for c in curves])
    x = np.vstack([c.x for c in curves])

    _, first, trace = np.unique(force, axis=0, return_index=True, return_inverse=True)
    trace = trace.ravel()
    if not np.allclose(x, x[first][trace], rtol=0, atol=1e-6):
        raise ValueError("Identical force traces have conflicting x axes")
    force, x = force[first], x[first]
    _, grid = np.unique(x.round(6), axis=0, return_inverse=True)
    grid = grid.ravel()
    meta["trace_id"] = trace + 1
    meta["axis_group"] = grid[trace] + 1
    votes = np.zeros_like(force, dtype=np.float32)
    np.add.at(votes, (trace, meta.observed_point.to_numpy() - 1), 1)
    target = votes.cumsum(axis=1) / votes.sum(axis=1, keepdims=True)
    return TrainingData(meta, force, x, grid, target)

"""The measures the rules read: similarity, a single step, a gradual change. The rules are in origin/model.py."""
import copy

import numpy as np
from scipy.optimize import nnls

from origin.evidence import pairs


def similarity(unexplained) -> np.ndarray:
    """Similarity of two frames: 1 minus the share of the pattern that no shift and blur explains (noise removed).
    1 is a perfect match; it falls as the frames differ in ways that a harmless change cannot produce."""
    return 1 - np.asarray(unexplained, float)


def frame_count(pair_values) -> int:
    return round((1 + np.sqrt(1 + 8 * len(pair_values))) / 2)


def step(values) -> tuple[float, float, int]:
    """One sudden change: the frame where it starts, the gap between the two groups of pairs, and a t value."""
    best, frames = (-np.inf, 0.0, 0), frame_count(values)
    for onset in range(1, frames):
        across = np.array([v for (i, j), v in zip(pairs(frames), values) if i < onset <= j])
        beside = np.array([v for (i, j), v in zip(pairs(frames), values) if not i < onset <= j])
        within = across.var() * len(across) + beside.var() * len(beside)
        spread = np.sqrt(within / max(len(values) - 2, 1) + 0.003 ** 2)
        best = max(best, (across.min() - beside.max(), (across.mean() - beside.mean()) / spread, onset))
    return best


def gradual(values) -> float:
    """Change built up over the series by a dose that acts steadily or levels off."""
    fits, frames = [], frame_count(values)
    for levelling in (0.7, 1.5, 3, 50):
        done = 1 - np.exp(-np.arange(frames) / levelling)
        design = np.array([[1, (done[j] - done[i]) / done[-1]] for i, j in pairs(frames)])
        weights, misfit = nnls(design, np.maximum(values, 0))
        fits.append((misfit, weights[1]))
    return min(fits)[1]


def decide(e: dict, case: dict, cfg: dict, use_dose: bool = True, use_specimen: bool = True,
           skip: tuple = ()) -> dict:
    """Name the cause of one recording. The rules and their order live in origin/model.py (OriginModel);
    this function is kept for the scripts that call it. skip leaves rules out."""
    from origin.model import OriginModel

    params = copy.deepcopy(cfg)
    params["decision"].update(use_dose=use_dose, use_specimen=use_specimen)
    return OriginModel(params).without(*skip).decide(e, case)

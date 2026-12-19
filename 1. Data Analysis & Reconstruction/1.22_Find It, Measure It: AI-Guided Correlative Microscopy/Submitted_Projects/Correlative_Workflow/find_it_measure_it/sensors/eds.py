"""EDS: window counts per line."""

import numpy as np

from find_it_measure_it.core import Channel

WINDOWS_KEV = {
    "Cu K": (7.948, 8.148),
    "Zn K": (8.538, 8.738),
    "Si K": (1.64, 1.84),
    "O K": (0.47, 0.57),
    "C K": (0.22, 0.32),
}


def window_counts(cube: Channel, start_kev: float, end_kev: float) -> np.ndarray:
    """Sum, per pixel, the energies with start ≤ E < end."""
    e = cube.energy_kev
    return cube.data[..., (e >= start_kev) & (e < end_kev)].sum(-1)


WALD_THRESHOLD = float(np.log(0.95 / 0.05))  # α = β = 0.05: ±2.944


def llr_binomial(zn: np.ndarray, cu: np.ndarray, f_cu: float, f_zn: float) -> np.ndarray:
    """Log binomial likelihood ratio of Zn-rich versus Cu-rich."""
    return zn * np.log(f_zn / f_cu) + cu * np.log((1 - f_zn) / (1 - f_cu))


def block_wald(
    zn: np.ndarray, cu: np.ndarray, f_cu: float, f_zn: float, threshold: float = WALD_THRESHOLD
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decide blocks using the Wald sequential test without assuming a class prior."""
    cumulative = np.cumsum(llr_binomial(zn, cu, f_cu, f_zn), axis=1)
    crossed = np.abs(cumulative) >= threshold
    decided = crossed.any(axis=1)
    index = np.where(decided, crossed.argmax(axis=1), cumulative.shape[1] - 1)
    steps = index + 1
    decision = np.sign(cumulative[np.arange(len(cumulative)), index])
    return steps, decision, decided

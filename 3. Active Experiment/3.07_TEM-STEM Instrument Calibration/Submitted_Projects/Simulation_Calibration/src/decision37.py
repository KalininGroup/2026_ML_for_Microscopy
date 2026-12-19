"""Restrict actions to profiles giving the observed focal spread at 200 kV."""

import numpy as np
from optics import compatible, spread, LIMITS
import score_profile as scorer

METHODS = ("midpoint", "generic200", "uniform", "maximin")


def choices(width, profile, n=1001):
    if not np.isfinite(width) or n < 3:
        raise ValueError("Invalid width or resolution")
    left, mid, right = compatible(width, profile)
    energies = np.linspace(right["dE"], left["dE"], n)
    scale = spread(1.0, energies, profile)
    cc = width / scale
    # Conditional density from independent uniform Cc and dE, since
    # d(width)/d(Cc) = scale. Use trapezoidal integration on dE.
    weights = 1 / scale
    weights[[0, -1]] *= 0.5
    weights /= weights.sum()

    def utility(c, e):
        return 50 * (
            np.exp(-abs(c - cc) / scorer.TOL["Cc"])
            + np.exp(-abs(e - energies) / scorer.TOL["dE"])
        )

    matrix = utility(cc[:, None], energies[:, None])

    def pair(e):
        c = width / spread(1.0, e, profile)
        return dict(Cc=float(np.clip(c, *LIMITS["Cc"]["allowed"])), dE=float(e))

    candidates = dict(
        midpoint=mid,
        generic200=pair(np.clip(0.7, energies[0], energies[-1])),
        uniform=pair(energies[np.argmax(matrix @ weights)]),
        maximin=pair(energies[np.argmax(matrix.min(axis=1))]),
    )
    diagnostic = {}
    for key, p in candidates.items():
        values = utility(p["Cc"], p["dE"])
        diagnostic[key] = dict(
            pair=p, conditional_mean=float(values @ weights), worst=float(values.min())
        )
    return candidates, diagnostic

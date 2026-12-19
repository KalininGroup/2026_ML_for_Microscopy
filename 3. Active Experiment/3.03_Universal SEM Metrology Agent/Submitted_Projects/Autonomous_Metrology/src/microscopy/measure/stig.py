"""Stigmator (stigY) from a coarse sweep, read as two line foci when there are two peaks.

Live, seed 4 (runs/stigexp, sandbox autoStig as reference, stigY 0.285): out of focus, an astigmatic beam has two
line foci, and each lands on the image plane at one stigY. So at a fixed focus the edge score peaks twice, at
stigY values symmetric about the right one: pillar lattice 0.0 and 0.6 (both 30 and 8 um views, both scan
rotations). align.autostig climbs to one of the two and stays there (pillars -0.01, M2 -0.16, M4 0.68). Near focus
the two merge into one peak (grating coupler: one peak at 0.30). Rule: two clear peaks -> their midpoint; one -> it.

Grid: 0.3 apart over -0.9 .. 0.9 (7 frames; main swept 16 frames 0.1 apart over -0.6 .. 0.9). On the 26 sweeps
recorded on 2026-12-17 (22 scored + 4 sandbox, runs/live-traces/live-2026-12-17), this grid's points (all but -0.9
were on main's grid) give the same show / does-not-show verdict on all 26, and with refocus.py's 0.1 refinement the
same stigY as main's 16 points within 0.023 on the 7 shown sweeps with an inner peak (tests/test_measure_refocus.py).
-0.9 is new: live um-lens-period peaked at the old -0.6 edge (its stigY was -0.55). Two peaks are told apart when
they are at least two grid steps (0.6) apart, like the pillar example above.
"""
from __future__ import annotations

import numpy as np

STIG_COARSE = np.round(np.linspace(-0.9, 0.9, 7), 3)  # 0.3 steps; a peak is ~0.2 wide (score / 5 at +-0.1)
SECOND_PEAK = 0.25  # a second peak counts if at least this share of the highest
DIP = 0.6  # ... and the score between them falls below this share of the lower peak
MIN_CONTRAST = 3.0  # best / median score below this: stig does not show at this view (live, 30 um: M4 1.2,
# pillars 4.5 and 6, grating 28; 2026-12-17 on this grid's points: shown peaks 4.3-592, flat sweeps 1.0-2.7)


def stig_contrast(scores) -> float:
    """best / median edge score of a sweep (negative scores count as 0)."""
    y = np.maximum(np.asarray(scores, dtype=float), 0.0)
    return float(y.max() / max(np.median(y), 1e-9))


def _refine(x: np.ndarray, y: np.ndarray, i: int) -> float:
    if 0 < i < len(y) - 1:
        den = y[i - 1] - 2 * y[i] + y[i + 1]
        if den < 0:
            return float(x[i] + 0.5 * (y[i - 1] - y[i + 1]) / den * (x[1] - x[0]))
    return float(x[i])


def best_stig(x: np.ndarray, y: np.ndarray) -> tuple[float, dict]:
    """stigY from a sweep (x ascending, evenly spaced; y = edge score)."""
    y = np.maximum(np.asarray(y, dtype=float), 0.0)
    peaks = [i for i in range(len(y)) if (i == 0 or y[i] > y[i - 1]) and (i == len(y) - 1 or y[i] >= y[i + 1])]
    top = max(peaks, key=lambda i: y[i])
    pairs = []
    for j in peaks:
        if j == top or y[j] < SECOND_PEAK * y[top]:
            continue
        lo, hi = sorted((j, top))
        if hi - lo >= 2 and y[lo:hi + 1].min() < DIP * min(y[j], y[top]):
            pairs.append(j)
    if not pairs:
        return _refine(x, y, top), {"peaks": [float(x[top])], "two": False}
    other = max(pairs, key=lambda j: y[j])
    a, b = _refine(x, y, top), _refine(x, y, other)
    return (a + b) / 2, {"peaks": sorted([a, b]), "two": True}

"""Next-line "vanish" detector: structure that disappears everywhere at once. Probe only, NOT built in.

Measured 2026-12-15 (c3_full_measure.py): beyond the no-gate trees it adds 0 detections on tune, tune_sparse
and official val; it only fires 1-8 lines earlier on a few scans the trees find anyway.

    from c3_vanish import VanishDetector
    van = VanishDetector()                  # fresh per scan
    e = van.step(y, row_trace, row_retrace)  # evidence of line y, 0 before line CALM

    F:/Anaconda/envs/microhack/python.exe results/track_a/c3_vanish.py   # self-check

Per line: local structure R = range of the trace in a W-px window (offset invariant). A column has structure
when R of the previous line exceeds STRUCT noise sigmas; it vanishes when R falls below half of that.
Evidence = vanished share of the structured columns (at least 100 in the denominator) times
min(structured columns / 300, 1), so a scene with little structure (a blob ending on a flat substrate) gives
little evidence. sigma comes from trace - retrace of lines 0..CALM-1, which are clean in every scan (onsets lie
in lines 103-921). A blunting tip does not trip it; abrupt fracture and debris on structured scenes do.
Probe and numbers: results/track_a/c3_nextline_*.py, results/track_a/c3_full_measure.py.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

W = 15        # window (px) of the local range
STRUCT = 8.0  # range above STRUCT * sigma is structure (noise floor of a 15-px range is ~3.5 sigma)
CALM = 100    # lines used for the noise sigma


class VanishDetector:
    """Causal per-line evidence; keeps only the previous line's range and the first CALM trace-retrace rows."""

    def __init__(self) -> None:
        self._diff: list[np.ndarray] = []
        self._thr = 0.0
        self._prev: np.ndarray | None = None

    def step(self, y: int, row_trace: np.ndarray, row_retrace: np.ndarray) -> float:
        t = np.asarray(row_trace, np.float64)
        R = maximum_filter1d(t, W) - minimum_filter1d(t, W)
        prev, self._prev = self._prev, R
        if y < CALM:
            self._diff.append(t - np.asarray(row_retrace, np.float64))
            if y == CALM - 1:
                d = np.concatenate(self._diff)
                self._thr = STRUCT * max(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2), 1e-6)
                self._diff = []
            return 0.0
        has = prev > self._thr
        n = int(has.sum())
        return float((has & (R < 0.5 * prev)).sum() / max(n, 100) * min(n / 300.0, 1.0))


def scan_evidence(trace: np.ndarray, retrace: np.ndarray) -> np.ndarray:
    """Evidence of every line of a scan, through the streaming class (same numbers as the detector)."""
    v = VanishDetector()
    return np.array([v.step(y, trace[y], retrace[y]) for y in range(trace.shape[0])])


def _self_check() -> None:
    rng = np.random.default_rng(0)
    n, m, sig = 300, 512, 0.05
    surf = np.zeros((n, m))
    surf[:, ::16] = 2.0  # spikes: structure in every window
    surf[200:] = 0.0     # all structure gone at line 200 (debris pickup on a grating)
    trace = surf + rng.normal(0, sig, surf.shape)
    retrace = surf + rng.normal(0, sig, surf.shape)
    e = scan_evidence(trace, retrace)
    assert np.all(e[:CALM] == 0.0)
    assert e[200] > 0.9 and np.all(e[CALM:200] < 0.05) and np.all(e[201:] == 0.0), (e[195:205], e[CALM:200].max())
    assert np.array_equal(scan_evidence(trace[:220], retrace[:220]), e[:220]), "depends on later lines"
    flat = np.zeros((n, m))  # no structure: no evidence at all
    assert scan_evidence(flat + rng.normal(0, sig, flat.shape), flat + rng.normal(0, sig, flat.shape)).max() == 0.0
    print("all checks passed")


if __name__ == "__main__":
    _self_check()

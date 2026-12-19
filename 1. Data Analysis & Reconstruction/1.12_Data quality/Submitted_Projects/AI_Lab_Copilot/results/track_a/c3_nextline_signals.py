"""C3 probe, step 1: causal next-line prediction surprise per scan line, cached for a subset of scans.

Run from the repo root:
    F:/Anaconda/envs/microhack/python.exe results/track_a/c3_nextline_signals.py
Writes ../HackathonNSF_ext/copilot_data/c3_nextline_signals.npz (keys `<list>_x`: (n_scans, 1024, n_sig) float32,
`labels` JSON, `names` JSON). Subset: tune 0..199, tune_sparse 0..199, clean_calib 1500..1699, clean_sparse
750..849 (held back), all official val. 3 worker processes. Delete the cache to recompute.

Every signal of line y uses lines <= y only; the noise sigma comes from lines 0..99 (always clean, onset >= 103):
sigma = 1.4826 * MAD(trace - retrace) / sqrt(2). Only the trace is used for prediction.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # first: sets the DLL folder

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from copilot.features.build import DATA

CACHE = DATA / "c3_nextline_signals.npz"
SUBSET = {"tune": range(0, 200), "tune_sparse": range(0, 200), "clean_calib": range(1500, 1700),
          "clean_sparse": range(750, 850)}
W = 15        # window (px) of the local range = "structure" at a column
STRUCT = 8.0  # local range above STRUCT * sigma counts as structure (noise floor of a 15-px range is ~3.5 sigma)
NAMES = ("e1", "e1s", "elin4", "elin8", "vanish", "vanish_lin", "appear", "chg", "relief", "dcontrast", "n_struct")


def lin_weights(k: int) -> np.ndarray:
    """Weights w_1..w_k (for lines y-1..y-k) of a least-squares line through k points, extrapolated to y."""
    t = -np.arange(1, k + 1, dtype=float)
    tb = t.mean()
    return 1.0 / k + (0.0 - tb) * (t - tb) / ((t - tb) ** 2).sum()


def _resid(X: np.ndarray, pred: np.ndarray) -> np.ndarray:
    r = X - pred
    return r - np.median(r, axis=1, keepdims=True)  # per-line offset (line noise, z drift) removed


def signals(t: np.ndarray, r: np.ndarray) -> np.ndarray:
    """(n_lines, len(NAMES)) per-line signals, causal. Lines without enough history are 0."""
    X = t.astype(np.float64)
    n = X.shape[0]
    d = (t[:100] - r[:100]).ravel()
    sig = max(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2), 1e-6)
    out = np.zeros((n, len(NAMES)))

    def mean_abs(res: np.ndarray, var_factor: float) -> np.ndarray:
        z = np.abs(res) / (sig * np.sqrt(var_factor))
        return np.minimum(z, 20.0).mean(axis=1)  # pure noise: 0.80

    # copy of the previous line
    r1 = np.zeros_like(X)
    r1[1:] = _resid(X[1:], X[:-1])
    out[1:, 0] = mean_abs(r1[1:], 2.0)
    # shift-tolerant copy: per pixel the best of shifts -2..2 of the previous line (oblique edges, x drift)
    best = np.full_like(X, np.inf)
    off = np.median(X[1:] - X[:-1], axis=1, keepdims=True)
    for s in range(-2, 3):
        best[1:] = np.minimum(best[1:], np.abs(X[1:] - np.roll(X[:-1], s, axis=1) - off))
    best[0] = 0
    out[1:, 1] = np.minimum(best[1:] / (sig * np.sqrt(2)), 20).mean(axis=1)
    # linear extrapolation in y per column from the last k lines
    for col, k in ((2, 4), (3, 8)):
        w = lin_weights(k)
        pred = sum(w[j] * X[k - 1 - j:n - 1 - j] for j in range(k))
        out[k:, col] = mean_abs(_resid(X[k:], pred), 1.0 + (w ** 2).sum())
    # local structure: range in a W-px window (offset invariant)
    R = maximum_filter1d(X, W, axis=1) - minimum_filter1d(X, W, axis=1)
    thr = STRUCT * sig
    prev = R[:-1]
    k = 4
    wl = lin_weights(k)
    Rlin = np.zeros_like(X)
    Rlin[k:] = np.maximum(sum(wl[j] * R[k - 1 - j:n - 1 - j] for j in range(k)), 0)
    has = prev > thr
    van = has & (R[1:] < 0.5 * prev)
    out[1:, 4] = van.sum(1) / np.maximum(has.sum(1), 100)
    has_l = Rlin[1:] > thr
    out[1:, 5] = (has_l & (R[1:] < 0.5 * Rlin[1:])).sum(1) / np.maximum(has_l.sum(1), 100)
    app = (R[1:] > thr) & (R[1:] > 2.0 * prev)
    out[1:, 6] = app.sum(1) / np.maximum((R[1:] > thr).sum(1), 100)
    # share of structured columns whose pixel is not explained by any nearby pixel of the previous line
    out[1:, 7] = ((best[1:] > 5 * sig * np.sqrt(2)) & has).sum(1) / np.maximum(has.sum(1), 100)
    # line relief (p99 - p1) and mean signed contrast change vs. the previous line, in sigma
    q = np.percentile(X, [1, 99], axis=1)
    out[:, 8] = (q[1] - q[0]) / sig
    out[1:, 9] = np.clip((R[1:] - prev) / sig, -50, 50).mean(1)
    out[:, 10] = (R > thr).sum(1)
    return out.astype(np.float32)


def generated(arg: tuple[str, int]) -> np.ndarray:
    from copilot.official import datasets
    scan = datasets.generate(datasets.label(*arg))
    return signals(scan["height_trace"], scan["height_retrace"])


def official(entry: dict) -> np.ndarray:
    t, r, _ = scoring.load_scan(entry)
    return signals(t, r)


def build() -> None:
    from copilot.official import datasets
    out, labels = {}, {}
    with ProcessPoolExecutor(3) as pool:
        for name, idx in SUBSET.items():
            out[name] = np.stack(list(pool.map(generated, [(name, i) for i in idx], chunksize=4)))
            labels[name] = [datasets.label(name, i) for i in idx]
            print(name, out[name].shape, flush=True)
        val = scoring.load_entries("val")
        out["val"] = np.stack(list(pool.map(official, val)))
        labels["val"] = [e["labels"] for e in val]
    np.savez(CACHE, **{f"{k}_x": v for k, v in out.items()}, labels=json.dumps(labels, default=str),
             names=json.dumps(NAMES))


if __name__ == "__main__":
    build()

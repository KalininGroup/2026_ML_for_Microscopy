"""Probe before building: does "sharpest valley" next to "sharpest top" separate tip damage from scene change?

Run from the repo root: python results/track_a/a5_convexity_probe.py
Idea: a blunt or doubled tip rounds the tops of the image but leaves the concave kinks (feet of objects) sharp;
a soft object is soft at both. So log(drop2_h / rise2_h) should fall with tip damage and not with the scene.
Per line AUC (visible damage against clean and pre-onset lines) of the present normalised drop and of the ratio.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # noqa: F401  first: sets the DLL folder

import numpy as np
from sklearn.metrics import roc_auc_score

from copilot.features.build import load
from copilot.features.lines import LAGS
from copilot.official import datasets

N_SCANS = 240


def third(v: np.ndarray) -> np.ndarray:
    """Third largest value per row."""
    return np.partition(v, -3, axis=1)[:, -3]


def job(arg: tuple[str, int]) -> np.ndarray:
    """(n_lines, 2 * len(LAGS)): drop2_h and rise2_h of every line of one list entry."""
    lab = datasets.label(*arg)
    scan = datasets.generate(lab)
    t, r = scan["height_trace"].astype(np.float64), scan["height_retrace"].astype(np.float64)
    z = np.minimum(t, r + np.median(t - r, axis=1, keepdims=True))
    out = []
    for sign in (1.0, -1.0):
        for h in LAGS:
            c = sign * z
            out.append(third(np.minimum(c[:, h:-h] - c[:, :-2 * h], c[:, h:-h] - c[:, 2 * h:])))
    return np.stack(out, axis=1)


if __name__ == "__main__":
    for name in ("tune_sparse", "tune"):
        F, vis, labels = load(name)
        with ProcessPoolExecutor(10) as pool:
            D = np.stack(list(pool.map(job, [(name, i) for i in range(N_SCANS)])))
        drop, rise = np.log(np.maximum(D[..., :6], 1e-3)), np.log(np.maximum(D[..., 6:], 1e-3))
        relief = np.log(np.maximum(F[:N_SCANS, :, 2], 1e-3))[..., None]
        seen = np.maximum.accumulate(vis[:N_SCANS], axis=1) > 0.3
        onset = np.array([lab["onset_line"] if lab["degradation_class"] else 10**6 for lab in labels[:N_SCANS]])
        lines = np.arange(F.shape[1])[None, :]
        info = F[:N_SCANS, :, 2] > 6 * F[:N_SCANS, :, 0]  # relief above the noise
        neg = (lines < onset[:, None]) & info & (lines >= 103)
        cls = np.array([lab["degradation_class"] for lab in labels[:N_SCANS]])
        print(f"\n{name}, {N_SCANS} scans. AUC per lag {LAGS} (0.5 = useless; below 0.5 = falls with damage)")
        for c in (1, 2, 3, 4):
            pos = seen & info & (cls == c)[:, None]
            y = np.r_[np.zeros(neg.sum()), np.ones(pos.sum())]
            for title, q in (("drop2 / relief (present)", drop - relief), ("drop2 / rise2 (new)", drop - rise),
                             ("rise2 / relief", rise - relief)):
                auc = [roc_auc_score(y, np.r_[q[..., k][neg], q[..., k][pos]]) for k in range(6)]
                print(f"  class {c} {title:>26}: " + "  ".join(f"{a:.2f}" for a in auc))

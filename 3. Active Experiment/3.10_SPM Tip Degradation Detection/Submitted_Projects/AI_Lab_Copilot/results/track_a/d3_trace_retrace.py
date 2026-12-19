"""Does trace against retrace carry a tip-change signal? Stored per-line measurements, no model fitted.

Run from the repo root: F:/Anaconda/envs/microhack/python.exe results/track_a/d3_trace_retrace.py
In the official simulator both passes of a line share one tip state and a change starts at a line boundary
(simulator/twin.py simulate_scan, tips.py tip_schedule), so a signal can only come from the limited descent rate.
Statistic: log residual(trace - retrace) in a window minus its log median over the 64 lines before, for 1, 8, 32 and
128 lines from the true onset; clean scans get the onsets of the damaged scans. AUC damaged against clean.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # noqa: F401  first: sets the DLL folder

import numpy as np
from scipy.stats import rankdata

from copilot.features.build import load
from copilot.features.lines import FEATURES


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    r = rankdata(np.r_[pos, neg])
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


print("columns:", FEATURES[:6])
for name in ("tune", "tune_sparse"):
    F, vis, labs = load(name)
    cls = np.array([lab["degradation_class"] for lab in labs])
    onset = np.array([lab["onset_line"] for lab in labs])
    rng = np.random.default_rng(0)
    clean = np.flatnonzero(cls == 0)
    fake = rng.choice(onset[cls > 0], clean.size)
    for k, what in ((1, "trace-retrace"), (4, "line-to-line drop"), (3, "line-to-line rise")):
        L = np.log(np.maximum(F[:, :, k], 1e-5))
        stat = lambda i, y, w: np.median(L[i, y:y + w]) - np.median(L[i, y - 64:y])
        print(f"{name}, {what}: AUC at window 1 / 8 / 32 / 128 lines")
        for c in (1, 2, 3, 4):
            idx = np.flatnonzero((cls == c) & (onset <= 1024 - 128))
            ok = fake <= 1024 - 128
            row = [auc(np.array([stat(i, onset[i], w) for i in idx]),
                       np.array([stat(i, y, w) for i, y in zip(clean[ok], fake[ok])])) for w in (1, 8, 32, 128)]
            print(f"   class {c} (n {idx.size})  " + "  ".join(f"{a:.2f}" for a in row))

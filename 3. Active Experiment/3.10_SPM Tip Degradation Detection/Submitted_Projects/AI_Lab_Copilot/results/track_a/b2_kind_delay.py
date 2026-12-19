"""How much better is the event kind when it is read some lines after the alarm? Stored model, offline.

Run from the repo root: F:/Anaconda/envs/microhack/python.exe results/track_a/b2_kind_delay.py
Scans of tune / tune_sparse with a valid alarm (first p_deg >= TAU at or after the true onset) and at least 256
lines left after it, so every delay is judged on the same scans. Kind = most likely class of the class trees.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # noqa: F401  first: sets the DLL folder

import numpy as np

from copilot.detect import tip_event as te
from copilot.features.build import load

DELAYS = (0, 8, 16, 32, 64, 128, 256)


def one(arg: tuple) -> list[int] | None:
    F, px, onset = arg
    model = te.load_model()
    X = te.temporal_scan(F, px)
    p = te.accumulate(te.predict(X, model["det"])[:, 0], model["smooth"])
    if p[-1] < te.TAU:
        return None
    hit = int(np.argmax(p >= te.TAU))
    if hit < onset or hit + DELAYS[-1] >= len(p):
        return None
    return [1 + int(k) for k in np.argmax(te.predict(X[[hit + d for d in DELAYS]], model["cls"]), axis=1)]


if __name__ == "__main__":
    for name in ("tune", "tune_sparse"):
        F, _, labs = load(name)
        dmg = [i for i, lab in enumerate(labs) if lab["degradation_class"] > 0]
        with ProcessPoolExecutor(6) as pool:
            out = list(pool.map(one, [(F[i], float(labs[i]["pixel_size_nm"]), labs[i]["onset_line"]) for i in dmg], chunksize=8))
        cls = np.array([labs[i]["degradation_class"] for i, k in zip(dmg, out) if k])
        K = np.array([k for k in out if k])
        print(f"{name}: {len(cls)} scans; kind right at delay {DELAYS}")
        print("  all     ", [f"{int((K[:, j] == cls).sum())}/{len(cls)}" for j in range(len(DELAYS))])
        for c in (1, 2, 3, 4):
            m = cls == c
            print(f"  class {c} ", [f"{int((K[m, j] == c).sum())}/{int(m.sum())}" for j in range(len(DELAYS))])

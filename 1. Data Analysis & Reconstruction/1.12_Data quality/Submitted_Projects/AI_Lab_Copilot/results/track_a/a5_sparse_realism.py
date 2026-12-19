"""Do our sparse scenes cover what the official clean SimuScan / afMLevel scans show in the detector's features?

Run from the repo root: python results/track_a/a5_sparse_realism.py
Per official clean non-analytic scan and per feature: the scan's extreme value over lines >= 103, and where it
falls among the same extreme of our clean sparse scans of that pixel size (percentile; 0 or 100 = outside).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # first: sets the DLL folder

import numpy as np

from copilot.detect import tip_event as te
from copilot.features.build import load
from copilot.features.lines import measure_scan

WATCH = ("drop1_1:e32_max", "drop1_4:e32_max", "drop2_1:e32_max", "drop1_1:e128_long", "drop2_1:e128_long",
         "drop1_2:e32", "asym_2:e32", "ghost_rho", "n_tops_e32", "info_frac", "log_relief", "sigma")


def extremes(X: np.ndarray) -> np.ndarray:
    """(2, n_features): smallest and largest value over the lines from FIRST_LINE on."""
    return np.stack([X[te.FIRST_LINE:].min(axis=0), X[te.FIRST_LINE:].max(axis=0)])


if __name__ == "__main__":
    Fc, _, labc = load("clean_sparse")
    ours: dict[float, list] = {}
    for i in range(0, len(labc), 3):
        px = float(labc[i]["pixel_size_nm"])
        ours.setdefault(px, []).append(extremes(te.temporal_scan(Fc[i], px)))
    ref = {px: np.stack(v) for px, v in ours.items()}
    idx = [te.NAMES.index(n) for n in WATCH]
    for split in ("val", "train"):
        for e in scoring.load_entries(split):
            lab = e["labels"]
            if lab["degradation_class"] or lab["sample_source"] == "analytic":
                continue
            t, r, info = scoring.load_scan(e)
            px = float(info["pixel_size_nm"])
            ex = extremes(te.temporal_scan(measure_scan(t, r, px).astype(np.float32), px))
            print(f"\n{split} {lab['scan_id']} {lab['sample_source']}/{lab['sample_category']} {px:g} nm/px "
                  f"(percentile among {len(ref[px])} of our clean sparse scans)")
            for name, j in zip(WATCH, idx):
                lo = (ref[px][:, 0, j] < ex[0, j]).mean() * 100
                hi = (ref[px][:, 1, j] < ex[1, j]).mean() * 100
                flag = "  <-- outside" if lo < 1 or hi > 99 else ""
                print(f"  {name:>20}: min {ex[0, j]:8.3f} ({lo:3.0f})   max {ex[1, j]:8.3f} ({hi:3.0f}){flag}")

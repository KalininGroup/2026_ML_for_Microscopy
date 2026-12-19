"""Per-scan outcome of the stored A2 model on the official val split (offline path, equal to the harness).

Run from the repo root: python results/track_a/a2_val_per_scan.py [tau]
Lists the clean scans, and every damaged scan that is missed, premature or not analytic.
"""
from __future__ import annotations

import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # first: sets the DLL folder

import numpy as np

from copilot.detect import tip_event as te
from copilot.features.lines import measure_scan


def p_deg(entry: dict) -> np.ndarray:
    t, r, info = scoring.load_scan(entry)
    px = float(info["pixel_size_nm"])
    model = te.load_model()
    X = te.temporal_scan(measure_scan(t, r, px).astype(np.float32), px)
    return te.accumulate(te.predict(X, model["det"])[:, 0], X[:, 3] > 0, model["smooth"])


if __name__ == "__main__":
    entries = scoring.load_entries("val")
    with ProcessPoolExecutor(10) as pool:
        P = list(pool.map(p_deg, entries))
    clean_max = sorted(p[-1] for e, p in zip(entries, P) if e["labels"]["degradation_class"] == 0)
    tau = float(sys.argv[1]) if len(sys.argv) > 1 else float(np.nextafter(clean_max[-1], 2))
    print(f"tau {tau:.4f}")
    count: Counter = Counter()
    order = sorted(zip(entries, P), key=lambda t: (t[0]["labels"]["sample_source"], t[0]["labels"]["degradation_class"]))
    for e, p in order:
        lab = e["labels"]
        what = f"{lab['sample_source']:8} {lab['sample_category']:16} {lab['pixel_size_nm']:g} nm/px"
        if lab["degradation_class"] == 0:
            print(f"clean     {what}  p max {p[-1]:.3f}")
            continue
        hit = int(np.argmax(p >= tau)) if p[-1] >= tau else -1
        out = "missed" if hit < 0 else ("premature" if hit < lab["onset_line"] else "valid")
        count[("analytic" if lab["sample_source"] == "analytic" else "other", out)] += 1
        if out != "valid" or lab["sample_source"] != "analytic":
            print(f"{out:9} {what}  class {lab['degradation_class']} onset {lab['onset_line']} observable "
                  f"{lab['first_observable_line']} max change {lab['max_abs_D_nm']:.1f} nm  p max {p[-1]:.3f}"
                  + (f"  at line {hit}" if hit >= 0 else ""))
    print(dict(sorted(count.items())))

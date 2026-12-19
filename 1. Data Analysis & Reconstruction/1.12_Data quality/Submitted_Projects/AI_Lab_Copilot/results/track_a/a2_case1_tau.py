"""Case 1 alarm level (FAR <= 5 % on the official mix) chosen without val: final p_deg of the official train
split's clean scans (offline path, equal to the harness) next to our held-back clean scans.

Run from the repo root: F:/Anaconda/envs/microhack/python.exe results/track_a/a2_case1_tau.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # first: sets the DLL folder

import numpy as np

from copilot.detect import tip_event as te
from copilot.features.build import DATA
from copilot.features.lines import measure_scan


def final_p(entry: dict) -> float:
    t, r, info = scoring.load_scan(entry)
    px = float(info["pixel_size_nm"])
    X = te.temporal_scan(measure_scan(t, r, px).astype(np.float32), px)
    return float(te.accumulate(te.predict(X, te.load_model()["det"])[:, 0], te.load_model()["smooth"])[-1])


if __name__ == "__main__":
    clean = [e for e in scoring.load_entries("train") if e["labels"]["degradation_class"] == 0]
    with ProcessPoolExecutor(6) as pool:
        p = list(pool.map(final_p, clean))
    for e, v in sorted(zip(clean, p), key=lambda x: -x[1]):
        lab = e["labels"]
        print(f"{e['scan_id']} {lab['sample_source']:9} {lab['sample_category']:18} {lab['pixel_size_nm']:.0f} nm/px  {v:.4f}")
    b = np.load(DATA / "probe_info_weight.npz")
    sm = te.load_model()["smooth"]
    ours = {k: np.array([te.accumulate(s.astype(float), sm)[-1] for s in b[f"{k}_s"]]) for k in ("clean_calib", "clean_sparse")}
    np.savez(DATA / "case1_clean_finals.npz", train=np.array(p), ids=np.array([e["scan_id"] for e in clean]),
             src=np.array([e["labels"]["sample_source"] for e in clean]), **ours)

"""Does the "only lines with structure move p_deg" gate cost detections? Official val, stored or given model.

Run from the repo root: python results/track_a/a2_gate_check.py [model.npz]
Seen in state_overview.png: a debris pickup on a grating wipes out the relief, every later line counts as
"without structure", and p_deg never moves. Compared: gate as built, and no gate (every line counts).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # first: sets the DLL folder

import numpy as np

from copilot.detect import tip_event as te
from copilot.features.lines import measure_scan

MODEL = Path(sys.argv[1]) if len(sys.argv) > 1 else te.MODEL


def run(entry: dict) -> tuple[np.ndarray, np.ndarray]:
    te.MODEL = MODEL
    t, r, info = scoring.load_scan(entry)
    px = float(info["pixel_size_nm"])
    X = te.temporal_scan(measure_scan(t, r, px).astype(np.float32), px)
    return te.predict(X, te.load_model()["det"])[:, 0], X[:, 3] > 0


if __name__ == "__main__":
    entries = scoring.load_entries("val")
    with ProcessPoolExecutor(10) as pool:
        S = list(pool.map(run, entries))
    te.MODEL = MODEL
    smooth = te.load_model()["smooth"]
    cls = np.array([e["labels"]["degradation_class"] for e in entries])
    onset = np.array([e["labels"]["onset_line"] for e in entries])
    for title, gate in (("gate as built", True), ("no gate", False)):
        P = np.stack([te.accumulate(s, info if gate else np.ones_like(info), smooth) for s, info in S])
        top = np.sort(P[cls == 0, -1])[::-1]
        for name, tau in (("tau just above the highest clean scan", float(np.nextafter(top[0], 2))), ("tau 0.915 (our clean scans)", 0.915)):
            hit = np.where(P[:, -1] >= tau, np.argmax(P >= tau, axis=1), -1)
            d = cls > 0
            lat = np.where((hit[d] >= onset[d]), hit[d] - onset[d], 1024 - onset[d])
            print(f"{title:14} {name:40} tau {tau:.3f}: missed {(hit[d] < 0).sum():2d}, premature "
                  f"{((hit[d] >= 0) & (hit[d] < onset[d])).sum()}, latency median {np.median(lat):.0f}, clean alarms "
                  f"{(hit[~d] >= 0).sum()} of {(~d).sum()}; three highest clean {np.round(top[:3], 3).tolist()}")

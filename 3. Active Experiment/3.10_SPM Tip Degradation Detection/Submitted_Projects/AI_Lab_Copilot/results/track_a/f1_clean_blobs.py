"""False-alarm rate of the stored alarm on many clean scans that imitate the official image-based "bacteria" scenes.

    conda run -n microhack python results/track_a/f1_clean_blobs.py --scans 600 --workers 8

Official simulator, tip and noise draws; the surface is OUR imitation (`sparse_blobs`: few soft blobs and rods, 50 nm),
because the organisers' SimuScan images and their loader are not in the package. Seeds 8,000,000 + i: in no fitting,
level-setting or track B list. Half 1 nm/px, half 5 nm/px. Detector: `TipEventDetector`, fed line by line.
Rows are appended to ../HackathonNSF_ext/copilot_data/f1_clean_blobs.jsonl (--out); a restart skips finished scans.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from copilot.official import datasets  # first: sets the DLL folder

import numpy as np

from copilot.detect.tip_event import TipEventDetector

NAME, BASE, N_MAX = "fresh_clean_blobs", 8_000_000, 100_000
datasets.LISTS.setdefault(NAME, {"base": BASE, "n": N_MAX, "classes": (0,), "kinds": ("sparse_blobs",)})
LEVELS = (0.886, 0.971)


def job(i: int) -> dict:
    """Final p_deg (a running maximum) of clean scan i."""
    t0 = time.perf_counter()
    lab = datasets.label(NAME, i)
    scan = datasets.generate(lab)
    info = {"scan_id": "x", "pixel_size_nm": lab["pixel_size_nm"], "n_lines": datasets.N, "n_columns": datasets.N}
    det = TipEventDetector(info)
    p = max(float(det.step(y, scan["height_trace"][y], scan["height_retrace"][y])[0]) for y in range(datasets.N))
    return {"i": i, "seed": lab["seed"], "px": lab["pixel_size_nm"], "p": p, "wall_s": time.perf_counter() - t0}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % interval of a rate."""
    p, d = k / n, 1 + z * z / n
    m, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (m - h) / d), min(1.0, (m + h) / d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", type=int, default=600)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT.parent / "HackathonNSF_ext" / "copilot_data" / "f1_clean_blobs.jsonl")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = {r["i"]: r for r in map(json.loads, a.out.read_text().splitlines())} if a.out.exists() else {}
    with ProcessPoolExecutor(a.workers) as pool, open(a.out, "a", encoding="utf-8") as f:
        for r in pool.map(job, [i for i in range(a.scans) if i not in rows]):
            rows[r["i"]] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
    rows = [rows[i] for i in range(a.scans)]
    assert all(r["seed"] == BASE + r["i"] and 0 <= r["p"] <= 1 for r in rows)
    print(f"{len(rows)} clean scans, median {np.median([r['wall_s'] for r in rows]):.1f} s per scan and worker")
    for t in LEVELS:
        for what, sel in (("all", rows), *((f"{px:g} nm/px", [r for r in rows if r["px"] == px]) for px in (1.0, 5.0))):
            k = sum(r["p"] >= t for r in sel)
            lo, hi = wilson(k, len(sel))
            print(f"level {t}: {what:8} {k}/{len(sel)} = {100 * k / len(sel):.1f} % [{100 * lo:.1f}, {100 * hi:.1f}]")
    print("all checks passed")

"""How long one frame costs, measured rather than assumed.

Median over held-out frames at 75 % missing, one core. The machine may be
running other work, so treat these as upper bounds.

Usage: python -I src/time_method.py
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
N_FRAMES = 6


def main():
    trips = C.triplets(C.index_sequences(os.path.join(ROOT, "data", "Images")),
                       C.HELD_SESSIONS)
    res = {}
    for kind in ["lines_regular", "holes", "region"]:
        ts = []
        for trip in trips[:N_FRAMES]:
            f0, f1, f2 = [C.load_frame(p) for p in trip[1:]]
            miss = C.make_mask(f2.shape, kind, 0.75, np.random.default_rng(0))
            t0 = time.time()
            C.recon_kalman_gated3(f2, miss, f1, prev2=f0,
                                  spatial=C.recon_biharmonic)
            ts.append(time.time() - t0)
        res[kind] = dict(n=len(ts), median_s=float(np.median(ts)),
                         min_s=float(np.min(ts)), max_s=float(np.max(ts)))
        print(f"  {kind:14s} median {np.median(ts):5.2f} s per frame, n={len(ts)}")
    res["note"] = ("one core, 75 % missing, held-out frames; the machine was "
                   "running other work, so these are upper bounds")
    with open(os.path.join(ROOT, "results", "timing_per_frame.json"), "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()

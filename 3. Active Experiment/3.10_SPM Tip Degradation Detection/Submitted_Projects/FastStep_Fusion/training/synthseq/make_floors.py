# -*- coding: utf-8 -*-
"""Derive per-feature normalisation floors from the 150 real TRAIN scans' first-100 rows
(always clean by spec; val is never used). Saves cache/floors.npz."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Extracted Challenge 3.10 participant package and the training workspace (raw-row caches).
PKG = Path(os.environ.get("CHALLENGE_PKG", str(HERE.parents[1] / "participant_package"))).resolve()
WS = Path(os.environ.get("CHALLENGE_WS", str(HERE.parents[1] / "work_cache"))).resolve()
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402

CACHE = Path(os.environ.get("CHALLENGE_CACHE", str(HERE / "cache")))


def one(e):
    sid = e["scan_id"]
    p = float(e["pixel_size_nm"])
    z = np.load(WS / "cache" / "raw" / f"train_{sid}.npz")
    Xt = F.transform_base(F.base_row_features(z["trace"].astype(np.float64),
                                              z["retrace"].astype(np.float64), p))
    med, mad = F.scan_baseline_stats(Xt, 100)
    return sid, mad, med


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    man = json.load(open(PKG / "data/release/train/manifest_train.json", encoding="utf-8"))
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(one, man, chunksize=4):
            res.append(r)
    M = np.array([r[1] for r in res])
    med = np.array([r[2] for r in res])
    floors = np.empty(F.N_BASE, np.float64)
    for j in range(F.N_BASE):
        v = M[:, j]
        q25 = float(np.quantile(v, 0.25))
        pos = v[v > 1e-9]
        q10p = float(np.quantile(pos, 0.10)) if pos.size >= 5 else 0.02
        floors[j] = max(q25, q10p, 0.005)
    np.savez(CACHE / "floors.npz", floors=floors, names=np.array(F.BASE_NAMES),
             mad_q05=np.quantile(M, 0.05, axis=0), mad_q50=np.quantile(M, 0.50, axis=0),
             med_q50=np.quantile(med, 0.50, axis=0))
    print("floors saved in %.1fs" % (time.time() - t0))
    for nm, fl, q50 in zip(F.BASE_NAMES, floors, np.quantile(M, 0.50, axis=0)):
        print(f"  {nm:12s} floor={fl:.4f} mad_q50={q50:.4f}")


if __name__ == "__main__":
    main()

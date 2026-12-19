"""Independent check: register every cryoET map against every cryoSXT mosaic.

If the method is locking onto biology and not onto the lamella outline, the
score of ET_i against mosaic_i must beat ET_i against mosaic_j for j != i.
n = 9 cells for 3 slabs.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import run_real as rr  # noqa: E402

RES = os.path.join(ROOT, "results")


def main():
    slabs = list(rr.SLABS)
    mos = {s: rr.load_mosaic(s) for s in slabs}
    ets = {s: rr.load_et(s) for s in slabs}
    mat = {}
    for i in slabs:
        for j in slabs:
            r = rr.do_reg(mos[j][0], mos[j][1], ets[i][0], ets[i][1],
                          0.20, 3.0, 13, tag=f"et{i}_mos{j}")
            mat[f"et{i}_mosaic{j}"] = dict(score=r["score"], psr=r["psr"],
                                           margin=r["margin"],
                                           quad_rms_px=r["quad_rms_px"],
                                           verdict=r["verdict"])
            print(f"  ET {i} -> mosaic {j}: psr={r['psr']:.2f} "
                  f"score={r['score']:.4f} {r['verdict']}", flush=True)
    wins = 0
    for i in slabs:
        row = sorted(((j, mat[f"et{i}_mosaic{j}"]["psr"]) for j in slabs),
                     key=lambda t: -t[1])
        if row[0][0] == i:
            wins += 1
    with open(os.path.join(RES, "crossslab.json"), "w") as f:
        json.dump(dict(matrix=mat, n_cells=len(mat), n_rows=len(slabs),
                       diagonal_wins=wins), f, indent=1)
    print(f"cross-slab: diagonal wins {wins}/{len(slabs)} rows (n = {len(mat)} cells)")


if __name__ == "__main__":
    main()

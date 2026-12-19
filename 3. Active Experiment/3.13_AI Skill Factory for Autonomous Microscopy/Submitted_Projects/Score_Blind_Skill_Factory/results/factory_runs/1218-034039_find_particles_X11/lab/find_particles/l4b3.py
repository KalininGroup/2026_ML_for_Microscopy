"""In-tile F1 sweep of measured-size windows at several underfocus values (truth used only to learn the potential)."""
import sys, math, itertools
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
from l4h import *

keys = sys.argv[1:] or ["U13000"]
for key in keys:
    a = Z[key]
    for closing in (2,):
        dets, info = S._detect(a, px, LO, k_thr=3.0, closing=closing)
        pts = info["pts"]
        areas = np.array([d["area"] for d in dets])
        for dd in dets:
            dpt = np.hypot(pts[:, 0] - dd["row"], pts[:, 1] - dd["col"]) * px
            dd["nn30"] = int((dpt < 30).sum()) - 1
            dd["nn45"] = int((dpt < 45).sum()) - 1
            dd["nn60"] = int((dpt < 60).sum()) - 1
        rows = []
        for nnk, nnm in (("nn30", 0), ("nn45", 0), ("nn60", 0), ("nn60", 9)):
            for dlo in (14.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 24.0):
                for dhi in (36.0, 40.0, 44.0, 48.0, 52.0):
                    out = []
                    for dd in dets:
                        if dd["cut"]:
                            continue
                        d_area = 2 * math.sqrt(dd["area"] / math.pi) * px
                        asp = dd["major"] / dd["minor"]
                        if not (dlo <= d_area <= dhi) or asp > 1.84 or dd[nnk] > nnm:
                            continue
                        if dd["area"] >= 30 and dd["solidity"] < 0.7:
                            continue
                        out.append((dd["col"], dd["row"], d_area))
                    sc = score(out)
                    rows.append((sc["f1"], nnk, nnm, dlo, dhi, sc))
        rows.sort(key=lambda r: -r[0])
        print(key, "closing", closing, "wanted in tile", len(W))
        for r in rows[:6]:
            print("  ", r[:5], {k: v for k, v in r[5].items() if k != "cats"}, r[5]["cats"])

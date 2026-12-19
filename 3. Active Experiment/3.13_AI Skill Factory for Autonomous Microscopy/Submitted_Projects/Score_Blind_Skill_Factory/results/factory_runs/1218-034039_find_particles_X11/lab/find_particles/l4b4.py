"""Physics window: d_est = d_area - 2*sqrt(lambda*U); accept lo*wl <= d_est <= hi*wh; isolation iso_f*hi.  In-tile F1."""
import sys, math, itertools
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
from l4h import *

LAM = 0.002508
Umap = {"U5000": 5000.0, "U6500": 6500.0, "U8000": 8000.0, "U10000": 10000.0, "U13000": 13000.0}
keys = sys.argv[1:] or ["U13000"]
for key in keys:
    a = Z[key]
    twoD = 2 * math.sqrt(LAM * Umap[key])
    print(key, "2*delta", round(twoD, 1))
    rows = []
    for closing, sm in ((2, 1.0), (3, 1.0), (2, 1.5)):
        dets, info = S._detect(a, px, LO, k_thr=3.0, sm=sm, closing=closing)
        pts = info["pts"]
        for dd in dets:
            dpt = np.hypot(pts[:, 0] - dd["row"], pts[:, 1] - dd["col"]) * px
            dd["dnn"] = np.sort(dpt)[1] if len(dpt) > 1 else 1e9
        for iso_f in (0.0, 1.0, 1.5, 2.0):
            for wl, wh in ((0.8, 1.1), (0.9, 1.1), (0.9, 1.2), (1.0, 1.1), (0.85, 1.0), (1.0, 1.0)):
                out = []
                for dd in dets:
                    if dd["cut"]:
                        continue
                    d_area = 2 * math.sqrt(dd["area"] / math.pi) * px
                    d_est = d_area - twoD
                    asp = dd["major"] / dd["minor"]
                    if not (LO * wl <= d_est <= HI * wh) or asp > 1.84:
                        continue
                    if dd["area"] >= 30 and dd["solidity"] < 0.7:
                        continue
                    if iso_f > 0 and dd["dnn"] < iso_f * HI:
                        continue
                    out.append((dd["col"], dd["row"], d_est))
                sc = score(out)
                rows.append((sc["f1"], closing, sm, iso_f, wl, wh, sc))
    rows.sort(key=lambda r: -r[0])
    for r in rows[:8]:
        print("  ", r[:6], {k: v for k, v in r[6].items() if k != "cats"}, r[6]["cats"])
    # the nominal choice
    for r in rows:
        if r[1] == 2 and r[2] == 1.0 and r[3] == 1.5 and r[4] == 0.9 and r[5] == 1.1:
            print("  nominal (closing 2, sm 1, iso 1.5hi, 0.9-1.1):", r[6])

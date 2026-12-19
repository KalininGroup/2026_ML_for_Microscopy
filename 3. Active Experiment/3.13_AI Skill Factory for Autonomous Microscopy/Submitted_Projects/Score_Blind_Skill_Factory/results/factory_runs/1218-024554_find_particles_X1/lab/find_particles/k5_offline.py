"""k5: offline re-analysis of the saved tiles of seeds 344 / 390 (exp1 pickles) with variants of _detect parameters."""
import importlib.util
import math
import pickle
import sys
import functools
import numpy as np

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
SK = sys.argv[1]
spec = importlib.util.spec_from_file_location("skx", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
orig_detect = mod._detect


def aspect_of(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


def f1(found, ps, ox, oy):
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x_nm"] - (x + ox), p["y_nm"] - (y + oy)) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i); tp += 1
                break
    pr = tp / len(found) if found else 0.0
    rc = tp / len(ps) if ps else 1.0
    return (2 * pr * rc / (pr + rc) if pr + rc else 0.0), len(found), tp, len(ps)


data = {}
for seed in (344, 390):
    r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    data[seed] = r


def run_variant(name, **kw):
    mod._detect = functools.partial(orig_detect, **kw) if kw else orig_detect
    res = []
    for seed, r in data.items():
        ox, oy = r["truth"]["offset_nm"]; cx, cy = r["truth"]["centre_nm"]
        lo, hi = r["params"]["size_nm"]; alo, ahi = r["params"]["aspect"]
        ps = [p for p in r["particles"] if abs(p["x_nm"] - cx - ox) <= 3000 and abs(p["y_nm"] - cy - oy) <= 3000
              and lo <= p["equivalent_diameter_nm"] <= hi and alo <= aspect_of(p) <= ahi]
        tiles = [dict(ij=t[0], x=t[1].astype(np.float64)) for t in r["tiles"]]
        out = r["out"]
        o = mod._analyse(tiles, out["pixel_nm"] * 1e-9, 1024, r["x0y0"][0], r["x0y0"][1], r["params"]["size_nm"], r["params"]["aspect"],
                         out["fringe_inflation_nm"], out["fringe_inflation_dark_nm"], False, False)
        found = [(p[0] - r["x0y0"][0] * 1e9, p[1] - r["x0y0"][1] * 1e9) for p in o["positions_nm"]]
        # positions_nm are x0*1e9 + vx ; the grader adds the frame offset ox -> compare in the same way as k4
        found = [(p[0], p[1]) for p in o["positions_nm"]]
        res.append(f1(found, ps, ox, oy))
    print("%-40s" % name, " | ".join("F1 %.3f f%d m%d/%d" % (a[0], a[1], a[2], a[3]) for a in res), " mean %.3f" % np.mean([a[0] for a in res]), flush=True)


if __name__ == "__main__":
    run_variant("baseline")
    for cc in (4, 6, 7):
        run_variant("close_coarse=%d" % cc, close_coarse=cc)
    for ra in (1.5, 1.7):
        run_variant("rod_asp=%.1f" % ra, rod_asp=ra)
    for k in (2.5, 3.5, 4.0):
        run_variant("k=%.1f" % k, k=k)
    for cf in (3, 5):
        run_variant("close_fine=%d" % cf, close_fine=cf)

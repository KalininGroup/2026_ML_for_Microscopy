"""Offline test of the new robust placement on the saved tiles of the failing seed-311 history (exp2)."""
import importlib.util
import math
import pickle
import numpy as np

LAB = "<repo>/results/factory_runs/1218-051538_find_particles_X18/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-051538_find_particles_X18/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill1", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

o = pickle.load(open(LAB + "exp2.pkl", "rb"))[311]
T = np.load(LAB + "tiles2_311.npy")
step = o["info"]["tile_step_nm"]
pxn = o["info"]["pixel_nm"]
tiles = [dict(ij=ij, cmd=(ij[0] * step, ij[1] * step), x=T[k].astype(np.float64)) for k, ij in enumerate(o["tiles"])]
geo = mod._geometry(tiles, {}, step, pxn)
print("pairs accepted", geo["n_pairs"], "dropped", geo["n_drop"], "median resid px", geo["resid_px"])
print("rotation deg", geo["axes"][2], "mirrored", geo["axes"][1], "ratios", geo["axes"][3])
pts = mod._box_grid()
n = T.shape[1]
edge = max(10, int(round(25.0 / pxn)))
cov, pimg = mod._covered(pts, geo, pxn, n, edge)
print("coverage", cov.mean())
nxt = mod._next_tile(pts, cov, pimg, geo, tiles, pxn, n, edge)
print("next tile cmd", nxt)

# detections with the new placement vs truth
res = mod._analyse(tiles, geo, 1.0 * pxn * 1e-9, n, o["info"]["x0y0"][0] if "x0y0" in o["info"] else 0.0,
                   o["info"]["x0y0"][1] if "x0y0" in o["info"] else 0.0, o["params"]["size_nm"], o["params"]["aspect"], cov, True)
allp = np.array([(p[0], p[1], p[2], p[3]) for p in o["allp"]])
lo, hi = o["params"]["size_nm"]; a_lo, a_hi = o["params"]["aspect"]
want = (allp[:, 2] >= lo) & (allp[:, 2] <= hi) & (allp[:, 3] >= a_lo) & (allp[:, 3] <= a_hi)
ps = allp[want]
found = [(x + o["ox"], y + o["oy"]) for x, y in res["positions_nm"]]
used = set(); tp = 0
for x, y in found:
    for i, p in enumerate(ps):
        if i not in used and math.hypot(p[0] - x, p[1] - y) <= 0.5 * p[2] + 5:
            used.add(i); tp += 1; break
P = tp / max(len(found), 1); R = tp / len(ps)
print("true", len(ps), "found", len(found), "matched", tp, "F1 %.3f" % (2 * P * R / (P + R)))

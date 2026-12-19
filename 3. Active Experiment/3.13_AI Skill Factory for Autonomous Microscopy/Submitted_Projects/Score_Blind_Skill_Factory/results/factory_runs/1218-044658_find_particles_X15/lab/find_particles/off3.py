"""Offline: try1 vs try0 analysis on saved tiles: time, equality of positions, F1 vs truth, background accuracy."""
import sys, pickle, math, time, importlib.util
import numpy as np
from scipy import ndimage as ndi

LAB = "results/factory_runs/1218-044658_find_particles_X15/lab/find_particles/"
base = "results/factory_runs/1218-044658_find_particles_X15/loop1/find_particles/"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m0 = load("sk0", base + "try0/skill.py")
m1 = load("sk1", base + "try1/skill.py")
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "seed%d.pkl" % seed, "rb"))
lo, hi = d["params"]["size_nm"]; a_lo, a_hi = d["params"]["aspect"]
T = d["truth"]
want = [t for t in T if lo <= t[2] <= hi and a_lo <= t[3] <= a_hi]


def f1(pos):
    used = set(); tp = 0
    for x, y in pos:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p[0] - x, p[1] - y) <= 0.5 * p[2] + 5:
                used.add(i); tp += 1; break
    pr = tp / len(pos) if pos else 0; rc = tp / len(want) if want else 1
    return (2 * pr * rc / (pr + rc) if pr + rc else 0.0), tp, len(pos), len(want)


n = d["tiles"][0][1].shape[0]
tl0 = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
tl1 = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
x0, y0 = d["x0y0"]
t = time.time(); r0 = m0._analyse(tl0, d["px"], n, x0, y0, d["params"]["size_nm"], d["params"]["aspect"]); t0 = time.time() - t
t = time.time(); r1 = m1._analyse(tl1, d["px"], n, x0, y0, d["params"]["size_nm"], d["params"]["aspect"], 2164.68); t1 = time.time() - t
print("seed", seed, "try0 analyse %.2fs  try1 analyse %.2fs" % (t0, t1))
print("try0 F1/tp/found/true", f1(r0["positions_nm"]), "links", r0["links"], "cov %.3f" % r0["coverage"])
print("try1 F1/tp/found/true", f1(r1["positions_nm"]), "links", r1["links"], "cov %.3f" % r1["coverage"])
print("rot deg", r0["axes_rotation_deg"], r1["axes_rotation_deg"], "ratios", r1["stage_step_ratio_x"], r1["stage_step_ratio_y"])
a = np.array(r0["positions_nm"]); b = np.array(r1["positions_nm"])
if len(a) and len(b):
    dd = np.array([np.min(np.hypot(a[:, 0] - p[0], a[:, 1] - p[1])) for p in b])
    print("try1 positions with no try0 position within 5 nm:", int((dd > 5).sum()), "of", len(b), "; max shift of the rest %.2f" % dd[dd <= 5].max() if (dd <= 5).any() else "")

# background accuracy on a synthetic raw image (flat field with vignetting, x = flattened tile from the data)
x = tl0[0]["x"]
yy, xx = np.mgrid[0:n, 0:n]
illum = 1.0 - 0.25 * (((yy - n / 2) ** 2 + (xx - n / 2) ** 2) / (n / 2) ** 2)
raw = 20000.0 * illum * (1.0 + x)
for sg in (40.0, 20.0):
    e = ndi.gaussian_filter(raw, sg * n / 1024.0 if sg == 40.0 else sg)
    f = m1._background(raw, sg * n / 1024.0 if sg == 40.0 else sg)
    print("background sigma", sg, "max rel diff %.2e  rms rel diff %.2e" % (np.abs(f / e - 1).max(), np.sqrt(np.mean((f / e - 1) ** 2))))
t = time.time(); [m0._prep(raw) for _ in range(3)]; ta = (time.time() - t) / 3
t = time.time(); [m1._prep(raw) for _ in range(3)]; tb = (time.time() - t) / 3
print("_prep time try0 %.3fs try1 %.3fs" % (ta, tb))

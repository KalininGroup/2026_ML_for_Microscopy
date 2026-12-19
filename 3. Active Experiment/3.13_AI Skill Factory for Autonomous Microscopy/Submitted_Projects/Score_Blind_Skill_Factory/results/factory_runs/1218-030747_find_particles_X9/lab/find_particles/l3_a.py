"""Offline analysis (loop2 try3): seed 28 / 199 stored tiles + truth. Where are the wanted particles lost?"""
import importlib.util, pickle, sys, math, collections
import numpy as np
from scipy import ndimage as ndi
import warnings
warnings.filterwarnings("ignore")
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
SK = "results/factory_runs/1218-030747_find_particles_X9/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk2", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seed = int(sys.argv[1])
r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
z = np.load(LAB + "exp1_tiles_seed%d.npz" % seed)
imgs, px = z["imgs"], float(z["px"])
lo, hi = r["params"]["size_nm"]
asp = r["params"]["aspect"]
A = np.array(r["out"]["log"]["axis_matrix_A"])
x0, y0 = r["centre"]
cent = [np.array([x0 + c[0], y0 + c[1]]) for c in r["out"]["log"]["tile_centres_rel_nm"]]
n = imgs.shape[1]
parts = r["parts"]


def inwin(p):
    return abs(p["sx"] - x0) <= 3000 and abs(p["sy"] - y0) <= 3000


wanted = [p for p in parts if inwin(p) and lo <= p["equivalent_diameter_nm"] <= hi and asp[0] <= p["asp"] <= asp[1]]
print("wanted", len(wanted), "in-window all", sum(inwin(p) for p in parts))
print("wanted by population", collections.Counter(p["population"] for p in wanted))


def to_pix(P, c):
    dvec = A @ (np.array(P) - c)
    return dvec[0] / px + (n - 1) / 2.0, dvec[1] / px + (n - 1) / 2.0


# per tile flat fields
flats = [mod._flat(imgs[i].astype(float), px) for i in range(len(imgs))]
res = []
s_nm = mod._smooth_nm(lo)
for p in wanted:
    best = None
    for ti in range(len(imgs)):
        cx, cy = to_pix((p["sx"], p["sy"]), cent[ti])
        e = min(cx, cy, n - 1 - cx, n - 1 - cy)
        if e < 40:
            continue
        if best is None or e > best[0]:
            best = (e, ti, cx, cy)
    if best is None:
        res.append((p, None))
        continue
    e, ti, cx, cy = best
    rr, valid = flats[ti]
    out = {}
    for tag, sn in (("s0", s_nm), ("s1", 2.5 * s_nm), ("s_d", 0.25 * p["equivalent_diameter_nm"])):
        s = max(0.8, sn / px)
        rs = ndi.gaussian_filter(rr, s)
        sig = 1.4826 * np.median(np.abs(rs[valid] - np.median(rs[valid])))
        iy, ix = int(round(cy)), int(round(cx))
        w = int(max(2, 0.3 * p["equivalent_diameter_nm"] / px))
        sub = rs[iy - w:iy + w + 1, ix - w:ix + w + 1] / sig
        out[tag] = float(sub.min())
    # edge energy
    hp = ndi.gaussian_filter(rr, 2.4 / px) - ndi.gaussian_filter(rr, 9.0 / px)
    se = max(1.5, 0.12 * lo / px)
    es = ndi.gaussian_filter(hp * hp, se)
    med = np.median(es[valid]); mad = 1.4826 * np.median(np.abs(es[valid] - med))
    w = int(max(2, 0.6 * p["equivalent_diameter_nm"] / px))
    sub = (es[iy - w:iy + w + 1, ix - w:ix + w + 1] - med) / mad
    out["edge"] = float(sub.max())
    res.append((p, out))

print("population / size bins: median z(s0), z(s1), z(s_d), edge, and frac with z<-zreq")
bins = [(40, 55), (55, 75), (75, 120)] if lo >= 40 else ([(20, 30), (30, 45), (45, 60)] if lo >= 20 else [(10, 14), (14, 20), (20, 30)])
for pop in sorted(set(p["population"] for p in wanted)):
    for (a, b) in bins:
        sel = [o for (p, o) in res if o is not None and p["population"] == pop and a <= p["equivalent_diameter_nm"] < b]
        if not sel:
            continue
        print(pop, (a, b), len(sel), "z_s0 %.1f z_s1 %.1f z_sd %.1f edge %.1f" % tuple(np.median([o[k] for o in sel]) for k in ("s0", "s1", "s_d", "edge")),
              "frac(zsd<-4.9) %.2f frac(edge>6) %.2f" % (np.mean([o["s_d"] < -4.9 for o in sel]), np.mean([o["edge"] > 6 for o in sel])))

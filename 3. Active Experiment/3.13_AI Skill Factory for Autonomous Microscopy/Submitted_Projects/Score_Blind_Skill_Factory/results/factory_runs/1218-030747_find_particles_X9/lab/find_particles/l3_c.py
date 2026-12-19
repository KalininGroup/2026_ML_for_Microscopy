"""Offline: ring radius of the fringe energy around TRUE centres (idea test only) vs true equivalent diameter, seed 28."""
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
A = np.array(r["out"]["log"]["axis_matrix_A"])
x0, y0 = r["centre"]
cent = [np.array([x0 + c[0], y0 + c[1]]) for c in r["out"]["log"]["tile_centres_rel_nm"]]
n = imgs.shape[1]
parts = [p for p in r["parts"] if abs(p["sx"] - x0) <= 3000 and abs(p["sy"] - y0) <= 3000 and p["shape"] == "cube"]
rng = np.random.default_rng(0)
tiles = [3, 6, 8]
fl = {ti: mod._flat(imgs[ti].astype(float), px) for ti in tiles}
es_t = {}
for ti in tiles:
    rr, valid = fl[ti]
    hp = ndi.gaussian_filter(rr, 1.5 / px) - ndi.gaussian_filter(rr, 9.0 / px)
    es = hp * hp
    med = np.median(es[valid]); mad = 1.4826 * np.median(np.abs(es[valid] - med))
    es_t[ti] = (es - med) / mad
rows = []
for p in parts:
    for ti in tiles:
        dv = A @ (np.array([p["sx"], p["sy"]]) - cent[ti])
        cx, cy = dv[0] / px + (n - 1) / 2, dv[1] / px + (n - 1) / 2
        if min(cx, cy, n - 1 - cx, n - 1 - cy) < 60:
            continue
        w = 40
        iy, ix = int(round(cy)), int(round(cx))
        sub = es_t[ti][iy - w:iy + w + 1, ix - w:ix + w + 1]
        yy, xx = np.mgrid[-w:w + 1, -w:w + 1]
        dist = np.hypot(yy - (cy - iy), xx - (cx - ix))
        ib = (dist).astype(int)
        cnt = np.bincount(ib.ravel())
        prof = np.bincount(ib.ravel(), weights=sub.ravel()) / np.maximum(cnt, 1)
        prof = prof[:w]
        sm = ndi.uniform_filter1d(prof, 3)
        k = int(np.argmax(sm[2:])) + 2
        # centroid-ish radius: energy weighted over r in [2, 0.8 hi]
        rmax = int(min(w - 1, 0.7 * hi / px))
        rr_ = np.arange(2, rmax)
        wgt = np.clip(prof[2:rmax], 0, None)
        rc = float((rr_ * wgt).sum() / max(wgt.sum(), 1e-9))
        rows.append((p["equivalent_diameter_nm"], p["size_nm"]["a"], 2 * (k + 0.5) * px, 2 * rc * px, prof.max()))
rows = np.array(rows)
print("n", len(rows))
for a, b in ((15, 25), (25, 35), (35, 45), (45, 60), (60, 90), (90, 130)):
    s = rows[(rows[:, 0] >= a) & (rows[:, 0] < b)]
    if len(s):
        print("true deq %d-%d n %d: argmax-ring d median %.1f p10 %.1f p90 %.1f | centroid d median %.1f p10 %.1f p90 %.1f | peak energy median %.1f" % (
            a, b, len(s), np.median(s[:, 2]), np.percentile(s[:, 2], 10), np.percentile(s[:, 2], 90), np.median(s[:, 3]), np.percentile(s[:, 3], 10), np.percentile(s[:, 3], 90), np.median(s[:, 4])))
c = np.polyfit(rows[:, 0], rows[:, 2], 1)
print("argmax fit %.2f x + %.1f resid %.1f" % (c[0], c[1], np.std(rows[:, 2] - np.polyval(c, rows[:, 0]))))
c = np.polyfit(rows[:, 0], rows[:, 3], 1)
print("centroid fit %.2f x + %.1f resid %.1f" % (c[0], c[1], np.std(rows[:, 3] - np.polyval(c, rows[:, 0]))))

"""Offline: outline (edge) blobs of seed-28 tiles vs truth. What do they match, and how good is the size?"""
import importlib.util, pickle, sys, math, collections
import numpy as np
from scipy import ndimage as ndi
from skimage import measure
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
parts = [p for p in r["parts"] if abs(p["sx"] - x0) <= 3300 and abs(p["sy"] - y0) <= 3300]
P = np.array([[p["sx"], p["sy"]] for p in parts])
D = np.array([p["equivalent_diameter_nm"] for p in parts])
isw = np.array([(lo <= p["equivalent_diameter_nm"] <= hi and asp[0] <= p["asp"] <= asp[1]) for p in parts])
rows = []
dark_rows = []
for ti in range(len(imgs)):
    d = imgs[ti].astype(float)
    fl = mod._flat(d, px)
    eb = mod._edge_blobs(fl[0], fl[1], px, lo)
    db = mod._detect(d, px, lo, hi, asp, {}, flat=fl)
    for tag, lst in (("edge", eb), ("dark", db)):
        for (cx, cy, dd, el, e) in lst:
            dv = np.array([(cx - (n - 1) / 2.0) * px, (cy - (n - 1) / 2.0) * px])
            Pw = cent[ti] + A.T @ dv
            dist = np.hypot(P[:, 0] - Pw[0], P[:, 1] - Pw[1])
            j = int(np.argmin(dist))
            ok = dist[j] <= 0.5 * D[j] + 5
            (rows if tag == "edge" else dark_rows).append((ti, Pw[0], Pw[1], dd, el, e, j if ok else -1, float(dist[j])))
print("edge blobs", len(rows), "dark(size ok) blobs", len(dark_rows))
rows = np.array(rows, dtype=float)
# unique true particles matched by edge blobs, interior only (edge px > 60)
inter = rows[rows[:, 5] > 60]
print("interior edge blobs", len(inter))
m = inter[inter[:, 6] >= 0]
print("matched to some true particle: %d (%.2f); to wanted: %d" % (len(m), len(m) / len(inter), sum(isw[int(j)] for j in m[:, 6])))
# composition of edge blobs
comp = collections.Counter()
for row in inter:
    j = int(row[6])
    if j < 0:
        comp["none"] += 1
    else:
        comp[parts[j]["population"] + (" W" if isw[j] else " o")] += 1
print(comp)
# size relation for MgO cubes (matched)
sel = [(row[3], D[int(row[6])], parts[int(row[6])]["size_nm"].get("a", 0)) for row in m if parts[int(row[6])]["shape"] == "cube"]
sel = np.array(sel)
print("cube matches", len(sel))
if len(sel):
    for a, b in ((20, 30), (30, 40), (40, 50), (50, 65), (65, 90), (90, 130)):
        s = sel[(sel[:, 1] >= a) & (sel[:, 1] < b)]
        if len(s):
            print("true deq %d-%d: n %d region d median %.1f (p10 %.1f p90 %.1f), diff median %.1f std %.1f" % (a, b, len(s), np.median(s[:, 0]), np.percentile(s[:, 0], 10), np.percentile(s[:, 0], 90), np.median(s[:, 0] - s[:, 1]), np.std(s[:, 0] - s[:, 1])))
    c = np.polyfit(sel[:, 1], sel[:, 0], 1)
    print("linear fit region_d = %.2f * true_d + %.1f ; resid std %.1f" % (c[0], c[1], np.std(sel[:, 0] - np.polyval(c, sel[:, 1]))))
# dark blob relation
dr = np.array(dark_rows, dtype=float)
dm = dr[dr[:, 6] >= 0]
print("dark blobs", len(dr), "matched", len(dm), "wanted", sum(isw[int(j)] for j in dm[:, 6]))
comp = collections.Counter()
for row in dr:
    j = int(row[6])
    comp["none" if j < 0 else parts[j]["population"] + (" W" if isw[j] else " o")] += 1
print("dark comp", comp)
# unmatched edge blobs: elongation / size distribution
un = inter[inter[:, 6] < 0]
print("unmatched edge blobs: n %d, d region pctl 10/50/90 %s, el median %.2f" % (len(un), np.percentile(un[:, 3], [10, 50, 90]).round(1), np.median(un[:, 4])))
print("min dist of unmatched to any true particle (nm) pctl:", np.percentile(un[:, 7], [10, 50, 90]).round(1))
pickle.dump({"rows": rows, "dark": dr}, open(LAB + "l3_b_seed%d.pkl" % seed, "wb"))

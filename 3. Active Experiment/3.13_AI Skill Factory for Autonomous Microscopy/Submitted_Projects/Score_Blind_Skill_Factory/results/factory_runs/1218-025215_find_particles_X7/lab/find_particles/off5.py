import importlib.util, json, math, itertools
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
d = np.load(LAB + "exp5_seed83.npz")
last = json.load(open(LAB + "exp5_last_seed83.json"))
px = 2.09005593
for k in ("t02", "t04", "t16"):
    c = mod._flat(d[k])
    cs = ndi.gaussian_filter(c, 1.0)
    print(k, "raw flat sd", c.std(), "robust", 1.4826 * np.median(np.abs(c - np.median(c))), "poisson", 1 / math.sqrt(d[k].mean()), "smoothed robust", 1.4826 * np.median(np.abs(cs - np.median(cs))))
parts = last["objects"]["particles"]
print("n particles in view", len(parts))
cen = np.array(last["centre_nm"])
P = np.array([[p["x_nm"], p["y_nm"]] for p in parts]) - cen
eq = np.array([p["equivalent_diameter_nm"] for p in parts])
shp = [p["shape"] for p in parts]
c16 = ndi.gaussian_filter(mod._flat(d["t16"]), 1.0)
n = 1024
best = None
for swap in (0, 1):
    for sx in (1, -1):
        for sy in (1, -1):
            for ang in np.arange(-12, 12.1, 1.0):
                a = math.radians(ang)
                R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                # pixel offset (col,row) of true offset vector v: q = M v / px
                base = np.array([[sx, 0], [0, sy]], dtype=float)
                if swap:
                    base = base @ np.array([[0, 1], [1, 0]], dtype=float)
                M = base @ R
                q = (M @ P.T).T / px + 0.5 * (n - 1)
                ok = (q[:, 0] > 5) & (q[:, 0] < n - 6) & (q[:, 1] > 5) & (q[:, 1] < n - 6) & (eq > 15)
                if ok.sum() < 5:
                    continue
                vals = ndi.map_coordinates(c16, [q[ok, 1], q[ok, 0]], order=1)
                score = -vals.mean()
                if best is None or score > best[0]:
                    best = (score, swap, sx, sy, ang, int(ok.sum()))
print("best mapping", best)
score, swap, sx, sy, ang, _ = best
a = math.radians(ang)
R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
base = np.array([[sx, 0], [0, sy]], dtype=float)
if swap:
    base = base @ np.array([[0, 1], [1, 0]], dtype=float)
M = base @ R
q = (M @ P.T).T / px + 0.5 * (n - 1)
fig, ax = plt.subplots(1, 2, figsize=(20, 10))
ax[0].imshow(c16, cmap="gray", vmin=-0.06, vmax=0.06)
for (qc, qr), e, s in zip(q, eq, shp):
    if 0 <= qc < n and 0 <= qr < n and e >= 10:
        ax[0].add_patch(plt.Circle((qc, qr), 0.5 * e / px + 3, fill=False, color={"cube": "r", "sphere": "g", "rod": "y"}[s], lw=0.6))
ax[1].imshow(c16[300:700, 300:700], cmap="gray", vmin=-0.08, vmax=0.04)
fig.savefig(LAB + "off5.png", dpi=60)
# contrast of true particles by size and shape
for s in ("cube", "sphere", "rod"):
    for lo_, hi_ in ((5, 10), (10, 20), (20, 40), (40, 200)):
        sel = np.array([(sh == s) and lo_ <= e < hi_ for sh, e in zip(shp, eq)])
        ok = sel & (q[:, 0] > 5) & (q[:, 0] < n - 6) & (q[:, 1] > 5) & (q[:, 1] < n - 6)
        if ok.sum():
            vals = np.array([c16[int(round(r)) - 1:int(round(r)) + 2, int(round(c)) - 1:int(round(c)) + 2].min() for c, r in q[ok]])
            print(s, lo_, hi_, "n", int(ok.sum()), "min-contrast median %.4f p10 %.4f p90 %.4f" % (np.median(vals), np.percentile(vals, 10), np.percentile(vals, 90)))

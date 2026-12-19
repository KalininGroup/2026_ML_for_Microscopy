"""Crops + radial profiles of matched wanted candidates (seed given), grouped by estimator ratio (low mode vs ok)."""
import sys, math, json, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1])
pre = "exp70" if seed == 7 else "exp110"
J = json.load(open(LAB + "%s_s%d.json" % (pre, seed)))
tiles = np.load(LAB + "%s_s%d_tiles.npy" % (pre, seed))
C = pickle.load(open(LAB + "off20_s%d.pkl" % seed, "rb"))["cands"]
truth = np.array(J["truth"]); wanted = np.array(J["wanted"]); px = J["info"]["px_nm"]
import importlib.util
spec = importlib.util.spec_from_file_location("sk_t", "results/factory_runs/1218-025215_find_particles_X7/loop5/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
rows = []
for d in C:
    if d["weak"] or d["tile"] != 0 or not (30 < d["col"] < 993 and 30 < d["row"] < 993):
        continue
    dist = np.hypot(truth[:, 0] - d["x"], truth[:, 1] - d["y"])
    i = int(np.argmin(dist))
    if dist[i] <= 0.5 * truth[i, 2] + 5 and wanted[i]:
        rows.append((d, i, d["eq"] / truth[i, 2]))
low = [r for r in rows if r[2] < 0.5][:8]
ok = [r for r in rows if r[2] >= 0.8][:8]
fig, ax = plt.subplots(4, 8, figsize=(24, 13))
for k, grp in enumerate((low, ok)):
    for j, (d, i, ra) in enumerate(grp):
        c = mod._flat(tiles[0])
        cs = ndi.gaussian_filter(c, 0.7)
        col, row = int(round(d["col"])), int(round(d["row"]))
        w = 22
        sub = cs[row - w:row + w + 1, col - w:col + w + 1]
        a = ax[2 * k, j]
        a.imshow(sub, cmap="gray", vmin=-0.012, vmax=0.012)
        a.set_title("true %.0f nm est/true %.2f z %.0f" % (truth[i, 2], ra, d["z"]), fontsize=9)
        a.axis("off")
        b = ax[2 * k + 1, j]
        rs, pr = [], []
        yy, xx = np.mgrid[-w:w + 1, -w:w + 1]
        g = np.hypot(yy, xx)
        pr = [sub[(g >= r - 0.5) & (g < r + 0.5)].mean() for r in range(0, w)]
        b.plot(pr)
        b.axvline(0.5 * truth[i, 2] / px, color="g")
        b.axvline(0.5 * d["eq"] / mod.VOL_FACTOR / px, color="r")
        b.set_ylim(-0.012, 0.006)
plt.tight_layout()
plt.savefig(LAB + "off21_s%d.png" % seed, dpi=50)
print(len(rows), len(low), len(ok))

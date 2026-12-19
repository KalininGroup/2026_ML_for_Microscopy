import json, sys, importlib.util
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk_t", "results/factory_runs/1218-025215_find_particles_X7/loop3/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = json.load(open(LAB + "exp61_s%d.json" % seed))
tiles = np.load(LAB + "exp61_s%d_tiles.npy" % seed)
K = {k: i for i, k in enumerate(d["keys"])}
C = np.array(d["cands"]); T = np.array(d["truth"])
orth = np.array(d["info"]["axes_matrix"]); px = d["info"]["px_nm"]
a_w = -orth.T * px
q = np.stack([C[:, K["col"]] - 511.5, C[:, K["row"]] - 511.5], 1)
cc = np.array([C[i, [K["x"], K["y"]]] - a_w @ q[i] for i in range(len(C))])
keys = np.round(cc, 1)
uniq = {}
for i, k in enumerate(map(tuple, keys)):
    uniq.setdefault(k, []).append(i)
cent = sorted(uniq.items(), key=lambda kv: -len(kv[1]))[:5]
print("tile centres", [(k, len(v)) for k, v in cent])
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
W = T[(T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= alo) & (T[:, 3] <= ahi)]
# which tile image is which? try each tile image against each centre: pick by detection correlation (use count of cands whose pixel
# location in the image is a local minimum of the smoothed contrast)
def score(img, c):
    cs = ndi.gaussian_filter(mod._flat(img), 1.0)
    ids = [i for i in uniq[tuple(np.round(c, 1))]]
    v = [cs[int(round(C[i, K["row"]])), int(round(C[i, K["col"]]))] for i in ids]
    return float(np.mean(v))
assign = {}
for ti in range(len(tiles)):
    best = min(cent, key=lambda kv: score(tiles[ti], np.array(kv[0])))
    assign[ti] = np.array(best[0])
print({k: v for k, v in assign.items()})
ti = 0
img = tiles[ti]; c = assign[ti]
cs = ndi.gaussian_filter(mod._flat(img), 1.0)
ainv = np.linalg.inv(a_w)
sel = []
for w in W:
    qq = ainv @ (w[:2] - c)
    col, row = qq[0] + 511.5, qq[1] + 511.5
    if 40 < col < 984 and 40 < row < 984:
        # nearest cand from this tile
        dist = np.hypot(C[:, K["x"]] - w[0], C[:, K["y"]] - w[1])
        j = int(np.argmin(dist))
        sel.append((w, col, row, C[j], dist[j]))
print("wanted in tile", len(sel))
big = [s for s in sel if s[0][2] >= 36]
rng = np.random.default_rng(1)
pick = [big[i] for i in rng.choice(len(big), 24, replace=False)]
fig, axs = plt.subplots(4, 6, figsize=(15, 10))
for a, (w, col, row, cj, dj) in zip(axs.ravel(), pick):
    r0, c0 = int(round(row)), int(round(col))
    sub = cs[r0 - 24:r0 + 25, c0 - 24:c0 + 25]
    a.imshow(sub, cmap="gray", vmin=-0.012, vmax=0.006, interpolation="nearest")
    a.set_title("true %.0f asp %.1f | est %.0f asp %.1f z %.0f d%.0f" % (w[2], w[3], cj[K["eq"]], cj[K["aspect"]], cj[K["z"]], dj), fontsize=8)
    a.add_patch(plt.Circle((24, 24), 0.5 * w[2] / px, fill=False, color="y", lw=0.8))
    a.axis("off")
plt.tight_layout(); plt.savefig(LAB + "ana61_s%d_crops.png" % seed, dpi=60)
# radial profile of wanted particles (true eq 34-60) averaged: contrast vs r/R
profs = []
for w, col, row, cj, dj in big:
    r0, c0 = int(round(row)), int(round(col))
    sub = ndi.gaussian_filter(mod._flat(img), 0.0)[r0 - 20:r0 + 21, c0 - 20:c0 + 21]
    yy, xx = np.mgrid[-20:21, -20:21]
    rr = np.hypot(yy - (row - r0), xx - (col - c0)) / (0.5 * w[2] / px)
    bins = np.linspace(0, 2.5, 11)
    p = [sub[(rr >= bins[i]) & (rr < bins[i + 1])].mean() for i in range(10)]
    profs.append(p)
profs = np.array(profs)
print("mean radial profile (r/R bins 0-2.5 step 0.25) for true eq>=36:", (np.median(profs, 0) * 1e3).round(2))

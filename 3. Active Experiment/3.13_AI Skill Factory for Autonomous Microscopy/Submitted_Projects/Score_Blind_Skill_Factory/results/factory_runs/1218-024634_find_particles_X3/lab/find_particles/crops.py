import pickle, sys, math, importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
SK = "results/factory_runs/1218-024634_find_particles_X3/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("t2", SK)
t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
seed = int(sys.argv[1])
d = pickle.load(open(OUT + "exp1_seed%d.pkl" % seed, "rb"))
tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
x0, y0 = d["x0y0"]; allp = d["allp"]; ox, oy = d["ox"], d["oy"]
px = d["px"]; pxn = px * 1e9; n = 1024
print(allp[0])
# replicate stitching
idx = {t["ij"]: k for k, t in enumerate(tiles)}
eqs = []
for k, t in enumerate(tiles):
    i, j = t["ij"]
    for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
        if nb in idx:
            s, pk, ncc = t2._shift(t["x"], tiles[idx[nb]]["x"])
            if pk > 8 and ncc > 0.1:
                eqs.append((k, idx[nb], -s, ncc))
N = len(tiles)
A = np.zeros((len(eqs) * 2 + 2, N * 2)); b = np.zeros(len(eqs) * 2 + 2)
for e, (k, l, s, wt) in enumerate(eqs):
    for c in range(2):
        A[2 * e + c, 2 * l + c] = wt; A[2 * e + c, 2 * k + c] = -wt; b[2 * e + c] = wt * s[c]
A[-2, 0] = 1; A[-1, 1] = 1
off, *_ = np.linalg.lstsq(A, b, rcond=None); off = off.reshape(N, 2)
r = t2._analyse(tiles, px, n, x0, y0, (40, 120), (3, 50), debug=True)
Rimg = np.array(r["image_to_stage"]).T  # Rimg
sel = [p for p in allp if p["shape"] == "rod" and 40 <= p["equivalent_diameter_nm"] <= 120 and p["size_nm"]["L"] / p["size_nm"]["d"] >= 3]
fig, axs = plt.subplots(4, 6, figsize=(18, 12))
for ax, p in zip(axs.ravel(), sel[:24]):
    vx = p["x_nm"] - ox - x0 * 1e9; vy = p["y_nm"] - oy - y0 * 1e9
    best = None
    for k in range(N):
        pr, pc = (Rimg.T @ np.array([vx, vy])) / pxn
        rr = pr - off[k, 0] + (n - 1) / 2; cc = pc - off[k, 1] + (n - 1) / 2
        de = min(rr, cc, n - 1 - rr, n - 1 - cc)
        if best is None or de > best[0]:
            best = (de, k, rr, cc)
    de, k, rr, cc = best
    R = 40
    r0, c0 = int(rr) - R, int(cc) - R
    if r0 < 0 or c0 < 0 or r0 + 2 * R > n or c0 + 2 * R > n:
        continue
    crop = tiles[k]["x"][r0:r0 + 2 * R, c0:c0 + 2 * R]
    ax.imshow(crop, cmap="gray", vmin=-0.2, vmax=0.2)
    s = p["size_nm"]
    om = np.array(p['orientation_matrix']); 
    ax.set_title('D%.0f L%.0f d%.0f buvw %s' % (p['equivalent_diameter_nm'], s['L'], s['d'], p['beam_direction_uvw']), fontsize=6)
plt.tight_layout(); plt.savefig(OUT + "crops2_%d.png" % seed, dpi=70)

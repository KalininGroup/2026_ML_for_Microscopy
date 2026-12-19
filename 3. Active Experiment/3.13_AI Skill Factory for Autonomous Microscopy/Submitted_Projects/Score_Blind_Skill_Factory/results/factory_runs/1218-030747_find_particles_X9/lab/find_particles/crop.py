import pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
seed, ti, cx, cy, w = [int(v) for v in sys.argv[1:6]]
R = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
Z = np.load(LAB + "exp1_tiles_seed%d.npz" % seed)
imgs, px = Z["imgs"], float(Z["px"])
log = R["out"]["log"]
A = np.array(log["axis_matrix_A"])
x0, y0 = R["centre"]
lo, hi = R["params"]["size_nm"]; a0, a1 = R["params"]["aspect"]
cen = np.array(log["tile_centres_rel_nm"]) + np.array([x0, y0])
n = imgs.shape[1]
d = imgs[ti]
sub = d[cy - w:cy + w, cx - w:cx + w]
fig, ax = plt.subplots(1, 2, figsize=(18, 9))
for a in ax:
    a.imshow(sub, cmap="gray", vmin=np.percentile(sub, 1), vmax=np.percentile(sub, 99), extent=(cx - w, cx + w, cy + w, cy - w))
pos = np.array(R["out"]["positions_nm"])
for p in R["parts"]:
    P = np.array([p["sx"], p["sy"]])
    c = A @ (P - cen[ti]) / px + (n - 1) / 2
    if not (cx - w <= c[0] < cx + w and cy - w <= c[1] < cy + w):
        continue
    wanted = lo <= p["equivalent_diameter_nm"] <= hi and a0 <= p["asp"] <= a1
    r = 0.5 * p["equivalent_diameter_nm"] / px
    ax[1].add_patch(plt.Circle(c, r, fill=False, color=("lime" if wanted else "cyan"), lw=1))
    ax[1].text(c[0], c[1] - r - 1, "%s %.0f" % (p["shape"][:3], p["equivalent_diameter_nm"]), color="yellow", fontsize=8)
for q in pos:
    c = A @ (q - cen[ti]) / px + (n - 1) / 2
    if cx - w <= c[0] < cx + w and cy - w <= c[1] < cy + w:
        ax[1].plot(c[0], c[1], "r+", ms=12)
ax[1].set_xlim(cx - w, cx + w); ax[1].set_ylim(cy + w, cy - w)
plt.tight_layout()
plt.savefig(LAB + "crop_seed%d_t%d_%d_%d.png" % (seed, ti, cx, cy), dpi=55)

import pickle, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
seed = int(sys.argv[1])
tile_i = int(sys.argv[2])
R = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
Z = np.load(LAB + "exp1_tiles_seed%d.npz" % seed)
imgs, px = Z["imgs"], float(Z["px"])
log = R["out"]["log"]
A = np.array(log["axis_matrix_A"])
x0, y0 = R["centre"]
lo, hi = R["params"]["size_nm"]; a0, a1 = R["params"]["aspect"]
cen = np.array(log["tile_centres_rel_nm"]) + np.array([x0, y0])
n = imgs.shape[1]
d = imgs[tile_i]
fig, ax = plt.subplots(1, 2, figsize=(20, 10))
for a in ax:
    a.imshow(d, cmap="gray", vmin=np.percentile(d, 1), vmax=np.percentile(d, 99))
pos = np.array(R["out"]["positions_nm"])
for p in R["parts"]:
    P = np.array([p["sx"], p["sy"]])
    dv = A @ (P - cen[tile_i])
    c = dv / px + (n - 1) / 2
    if not (0 <= c[0] < n and 0 <= c[1] < n):
        continue
    wanted = lo <= p["equivalent_diameter_nm"] <= hi and a0 <= p["asp"] <= a1
    r = 0.5 * p["equivalent_diameter_nm"] / px
    ax[1].add_patch(plt.Circle(c, r, fill=False, color=("lime" if wanted else "cyan"), lw=1))
for q in pos:
    dv = A @ (q - cen[tile_i])
    c = dv / px + (n - 1) / 2
    if 0 <= c[0] < n and 0 <= c[1] < n:
        ax[1].plot(c[0], c[1], "r+", ms=10)
plt.tight_layout()
plt.savefig(LAB + "ana1_seed%d_tile%d.png" % (seed, tile_i), dpi=60)
print("saved")

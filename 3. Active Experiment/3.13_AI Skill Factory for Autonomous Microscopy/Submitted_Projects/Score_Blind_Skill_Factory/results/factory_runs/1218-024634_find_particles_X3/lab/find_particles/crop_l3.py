import sys, os, pickle, math
sys.path.insert(0, os.getcwd())
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
R = "results/factory_runs/1218-024634_find_particles_X3/"
seed = int(sys.argv[1])
d = pickle.load(open(R + "lab/find_particles/l3_seed%d.pkl" % seed, "rb"))
t0 = d["tiles"][0][1].astype(np.float64)
px = d["px"] * 1e9
x0, y0 = d["x0y0"]; ox, oy = d["ox"], d["oy"]
allp = d["allp"]
lo, hi = d["params"]["size_nm"]
M = np.array([[0.9940995, -0.1084717], [0.1084717, 0.9940995]])   # image_to_stage (v = (pr,pc) px*pxn @ M)
Mi = np.linalg.inv(M)
n = t0.shape[0]
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
s = ndi.gaussian_filter(t0, 1.0)
for a_, im, ttl in ((ax[0], t0, "raw flattened"), (ax[1], s, "smoothed 1px")):
    a_.imshow(im, cmap="gray", vmin=-0.08, vmax=0.08)
    a_.set_title(ttl)
for p in allp:
    v = np.array([p["x_nm"] - ox - x0 * 1e9, p["y_nm"] - oy - y0 * 1e9])
    pr, pc = (v @ Mi) / px + (n - 1) / 2.0
    if not (0 <= pr < n and 0 <= pc < n):
        continue
    D = p["equivalent_diameter_nm"]
    wanted = lo <= D <= hi
    col = {"cube": "lime", "rod": "cyan", "sphere": "yellow"}[p["shape"]] if wanted else "red"
    for a_ in ax:
        a_.add_patch(plt.Circle((pc, pr), D / 2 / px, fill=False, color=col, lw=0.8))
for a_ in ax:
    a_.set_xlim(300, 700); a_.set_ylim(700, 300)
plt.tight_layout()
plt.savefig(R + "lab/find_particles/crop_l3_%d.png" % seed, dpi=80)

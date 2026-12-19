"""Seed 413: tile 0 (start view) with the true particles overlaid (green = wanted, grey = other) to see why the wanted
ones are not detected."""
import pickle, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
d = pickle.load(open(LAB + "x2_seed413.pkl", "rb"))
out, prm = d["out"], d["params"]
lo, hi = prm["size_nm"]
amin, amax = prm["aspect"]
tiles = [r for r in d["rec"] if r["n"] >= 1024]
pix = out["pixel_nm"]
t = tiles[0]
a = t["data"].astype(float)
n = a.shape[0]
c = (n - 1) / 2.0
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
lim = np.percentile(a, [1, 99])
for k in range(2):
    ax[k].imshow(a, cmap="gray", vmin=lim[0], vmax=lim[1])
I2S = np.array(out["image_to_stage"])
M = np.linalg.inv(I2S)                     # stage nm -> image px (pix units)
for p in d["particles"]:
    q = M @ np.array([p["x"] - d["start"][0], p["y"] - d["start"][1]]) / pix
    x, y = q[0] + c, q[1] + c
    if not (0 <= x < n and 0 <= y < n):
        continue
    w = lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax
    ax[1].add_patch(plt.Circle((x, y), max(p["eqd"] / 2 / pix, 2), fill=False, color="lime" if w else "cyan", lw=1.0 if w else 0.4))
ax[0].set_title("start view (raw)")
ax[1].set_title("green: wanted (%g-%g nm, asp %g-%g); cyan: other" % (lo, hi, amin, amax))
fig.tight_layout()
fig.savefig(LAB + "x3_view413.png", dpi=70)
print("saved", a.shape, "pix", pix, "tile0 stage", t["stage"], "start", d["start"])

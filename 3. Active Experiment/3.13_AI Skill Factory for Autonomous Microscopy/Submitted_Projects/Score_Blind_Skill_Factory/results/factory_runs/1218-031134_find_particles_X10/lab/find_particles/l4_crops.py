import pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "l3_seed%d.pkl" % seed, "rb"))
out, rec, tr = d["out"], d["rec"], d["particles"]
M = np.array(out["image_to_stage"])
offs = np.array(out["tile_offsets_px"])
pix = out["pixel_nm"]
x0n, y0n = d["truth"]["centre_nm"]
lo, hi = d["params"]["size_nm"]
amin, amax = d["params"]["aspect"]
img = rec[0]["data"].astype(float)
n = img.shape[0]
c = (n - 1) / 2.0
rng = np.random.default_rng(1)
items = []
for i, p in enumerate(tr):
    pos = np.array([p["x"] - x0n, p["y"] - y0n])
    q = M.T @ pos / pix            # stage -> image (M orthogonal)
    xy = q + c
    if 80 < xy[0] < n - 80 and 80 < xy[1] < n - 80:
        want = lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax
        items.append((i, xy, want, p))
wanted = [it for it in items if it[2]]
unw = [it for it in items if not it[2]]
rng.shuffle(wanted)
rng.shuffle(unw)
sel = wanted[:8] + unw[:8]
fig, ax = plt.subplots(4, 4, figsize=(12, 12))
for a, (i, xy, w, p) in zip(ax.ravel(), sel):
    x, y = int(round(xy[0])), int(round(xy[1]))
    cr = img[y - 40:y + 40, x - 40:x + 40]
    a.imshow(cr, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99))
    a.set_title("%s %s eqd %.0f asp %.1f" % ("WANT" if w else "no", p["shape"], p["eqd"], p["asp"]), fontsize=8)
    a.axis("off")
plt.tight_layout()
plt.savefig(LAB + "l4_crops_%d.png" % seed, dpi=70)
print("saved", len(wanted), len(unw), pix)

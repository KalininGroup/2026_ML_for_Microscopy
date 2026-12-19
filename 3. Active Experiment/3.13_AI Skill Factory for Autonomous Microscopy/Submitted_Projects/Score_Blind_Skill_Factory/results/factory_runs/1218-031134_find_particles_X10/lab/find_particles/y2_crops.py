"""Montage of crops of wanted compact particles (seed 413 recorded tiles), smoothed 1.2 px."""
import importlib.util, pickle, sys
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try2", ROOT + "loop2/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = 413
d = pickle.load(open(LAB + "x2_seed%d.pkl" % seed, "rb"))
out, prm = d["out"], d["params"]
lo, hi = prm["size_nm"]
tiles = [r for r in d["rec"] if r["n"] >= 1024]
offs = out["tile_offsets_px"]
inv = np.linalg.inv(np.array(out["image_to_stage"]))
pix = out["pixel_nm"]
centre = (tiles[0]["data"].shape[0] - 1) / 2.0
n = tiles[0]["data"].shape[0]
flats = [ndi.gaussian_filter(mod._flat(t["data"].astype(float), pix), 1.2) for t in tiles]
want = [p for p in d["particles"] if lo <= p["eqd"] <= hi and 1.0 <= p["asp"] <= 1.6]
crops = []
for p in want:
    pos = np.array([p["x"] - d["start"][0], p["y"] - d["start"][1]])
    if abs(pos[0]) > 3000 or abs(pos[1]) > 3000:
        continue
    q = inv @ pos / pix
    best = None
    for k, off in enumerate(offs):
        xy = q - np.array(off) + centre
        m = min(xy[0], xy[1], n - 1 - xy[0], n - 1 - xy[1])
        if best is None or m > best[0]:
            best = (m, k, xy)
    m, k, xy = best
    if m < 25:
        continue
    x0, y0 = int(round(xy[0])), int(round(xy[1]))
    crops.append((flats[k][y0 - 20:y0 + 21, x0 - 20:x0 + 21], p))
print(len(crops))
fig, axs = plt.subplots(6, 8, figsize=(16, 12))
for ax, (c, p) in zip(axs.ravel(), crops[:48]):
    ax.imshow(c, cmap="gray", vmin=-0.02, vmax=0.02)
    ax.set_title("%s eqd %.0f" % ("".join("%s=%.0f " % (k, v) for k, v in p["size"].items()), p["eqd"]), fontsize=7)
    ax.axis("off")
plt.tight_layout()
plt.savefig(LAB + "y2_crops.png", dpi=70)

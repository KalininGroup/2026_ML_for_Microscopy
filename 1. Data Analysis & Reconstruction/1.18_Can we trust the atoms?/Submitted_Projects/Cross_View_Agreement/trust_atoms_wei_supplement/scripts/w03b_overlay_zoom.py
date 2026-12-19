"""Zoomed reference overlays (references only) for the lowest-proxy and visually ambiguous images."""
import sys, csv
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W = Path(__file__).resolve().parents[1]; D = W / "data/prepared/wei-experimental"
ids = sys.argv[1:]
fig, axes = plt.subplots(2, (len(ids) + 1) // 2, figsize=(4 * ((len(ids) + 1) // 2), 8.4))
for ax in axes.ravel(): ax.axis("off")
for ax, i in zip(axes.ravel(), ids):
    z = np.load(D / "images" / f"{i}.npz", allow_pickle=False); img, xy = z["image"], z["xy"]
    h, w = img.shape; c = min(h, w, 112); y0, x0 = (h - c) // 2, (w - c) // 2
    ax.imshow(img[y0:y0 + c, x0:x0 + c], cmap="gray")
    m = (xy[:, 0] >= x0) & (xy[:, 0] < x0 + c) & (xy[:, 1] >= y0) & (xy[:, 1] < y0 + c)
    ax.scatter(xy[m, 0] - x0, xy[m, 1] - y0, s=30, facecolors="none", edgecolors="#00e5b0", linewidths=1)
    ax.set_title(f"{i} centre {c}x{c} px", fontsize=9)
fig.tight_layout(); fig.savefig(W / "outputs/overlay_check/zoom_check.png", dpi=100)

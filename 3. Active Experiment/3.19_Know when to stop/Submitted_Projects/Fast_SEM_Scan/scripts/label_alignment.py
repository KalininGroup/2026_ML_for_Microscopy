"""Offset of each view relative to the common label (edge correlation). Fits nothing."""
import csv, json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA, OUT = Path("data/processed"), Path("results/data_checks")
VIEWS = ("bse_low", "bse_high", "se_low", "se_high")
W = 768

def centre(x):
    h, w = x.shape; t, l = (h - W) // 2, (w - W) // 2
    return x[t:t + W, l:l + W]

def edges(x):
    x = ndi.gaussian_filter(x.astype(float), 2)
    g = centre(np.hypot(ndi.sobel(x, 0), ndi.sobel(x, 1)))
    return (g - g.mean()) / (g.std() + 1e-9)

def offset(ref, mov):
    cc = np.fft.irfft2(np.fft.rfft2(ref) * np.conj(np.fft.rfft2(mov)), s=ref.shape) / ref.size
    dy, dx = np.unravel_index(np.argmax(cc), cc.shape)
    zero = float(cc[0, 0])
    dy = dy - W if dy > W // 2 else dy; dx = dx - W if dx > W // 2 else dx
    return int(dy), int(dx), float(cc.max()), zero

rows = []
index = json.loads((DATA / "index.json").read_text())["regions"]
for region in index:
    roi = region["roi"]
    label = np.load(DATA / "labels" / f"{roi}.npy").astype(float)
    le = edges(label)
    for v in VIEWS:
        im = np.load(DATA / "images" / f"{roi}__{v}.npy")
        dy, dx, peak, zero = offset(le, edges(im))
        rows.append({"roi": roi, "view": v, "dy": dy, "dx": dx, "peak": round(peak, 3), "at_zero": round(zero, 3)})
        print(f"{roi:28s} {v:9s} dy={dy:+4d} dx={dx:+4d} peak={peak:.3f} at_zero={zero:.3f}")
with (OUT / "label_alignment.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

for roi in ("Q980_0h_WC_Overview_Nital", "AsCast_Detail_Nital", "Q980_9h_AC_Overview_Nital", "AsCast_Detail_Vilella"):
    label = np.load(DATA / "labels" / f"{roi}.npy")
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.4))
    for a, v in zip(ax, VIEWS):
        im = np.load(DATA / "images" / f"{roi}__{v}.npy")
        s = np.s_[380:636, 380:636]
        a.imshow(im[s], cmap="gray"); a.contour(label[s], levels=[0.5], colors="magenta", linewidths=0.8)
        a.set_title(v); a.axis("off")
    fig.suptitle(roi + "  (central 256 px, label outline in magenta)")
    fig.tight_layout(); fig.savefig(OUT / f"overlay_{roi}.png", dpi=80); plt.close(fig)

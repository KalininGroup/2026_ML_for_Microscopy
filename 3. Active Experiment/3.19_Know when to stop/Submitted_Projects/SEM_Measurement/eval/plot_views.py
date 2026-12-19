"""Comparative figure of the 4 views + mask, and descriptive contrast table.

Exploratory analysis (Day 1 of the starter plan). Uses the masks to DESCRIBE
the contrast; none of this is used to tune thresholds, polarity or gates.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reliable_sem.core import Dataset, normalize

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ["bse_low", "bse_high", "se_low", "se_high"]
ds = Dataset(ROOT / "starter/data/processed")

# 1) Contrast per view and ROI: normalized means inside/outside carbide.
rows = []
for r in ds.regions:
    m = ds.label(r["roi"])
    for v in VIEWS:
        a = normalize(ds.image(r["roi"], v))
        mc, mm = a[m].mean(), a[~m].mean()
        sd = np.sqrt((a[m].var() + a[~m].var()) / 2)
        rows.append(dict(roi=r["roi"], specimen=r["specimen"],
                         etch=r["roi"].split("_")[-1], kind=r["roi"].split("_")[-2],
                         view=v, frac=float(m.mean()), carb=float(mc), matrix=float(mm),
                         d_prime=float((mc - mm) / sd)))
df = pd.DataFrame(rows)
out = ROOT / "results/exploration"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "view_contrast.csv", index=False)
pd.set_option("display.width", 200)
print(df.pivot_table(index="roi", columns="view", values="d_prime").round(2)[VIEWS])
print(df.groupby(["view", "etch"]).d_prime.agg(["mean", "min", "max"]).round(2))
print(df.groupby("roi").frac.first().round(3))

# 2) Figure: 4 ROIs × (4 views + mask), full panel + central zoom.
ROIS = ["AsCast_Detail_Nital", "AsCast_Overview_Vilella",
        "Q980_0h_WC_Overview_Vilella", "Q980_9h_AC_Detail_Vilella"]
Z = 256  # side of the central zoom (px)
for zoom in (False, True):
    fig, axes = plt.subplots(len(ROIS), 5, figsize=(13, 2.75 * len(ROIS)))
    for i, roi in enumerate(ROIS):
        m = ds.label(roi)
        c = 512 - Z // 2
        sl = np.s_[c:c + Z, c:c + Z] if zoom else np.s_[:, :]
        for j, v in enumerate(VIEWS):
            ax = axes[i, j]
            ax.imshow(ds.image(roi, v)[sl], cmap="gray", interpolation="nearest" if zoom else "antialiased")
            dp = df[(df.roi == roi) & (df.view == v)].d_prime.item()
            ax.set_title(f"{v}  d'={dp:+.2f}", fontsize=9)
        axes[i, 4].imshow(m[sl], cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        axes[i, 4].set_title(f"mask  f={m.mean():.3f}", fontsize=9)
        axes[i, 0].set_ylabel(roi.replace("_", " "), fontsize=9)
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(("Central zoom 256 px" if zoom else "Crop 1024 px")
                 + " · d' = (carbide − matrix)/σ in normalized intensity (descriptive)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    p = ROOT / f"figures/views_{'zoom' if zoom else 'full'}.png"
    fig.savefig(p, dpi=110)
    print(p)

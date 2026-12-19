"""Figura de ejemplo para el video/documento: imagen con huecos | relleno | incertidumbre (std).

Uso: python make_example.py [dataset ...]   -> out/example_<dataset>.png
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from data import DATASETS, OUT_DIR, load  # noqa: E402
from uncertainty import predict  # noqa: E402

KINDS = ["scan_lines", "lakes"]


def one(ds):
    data, manifest = load(ds)
    with open(os.path.join(OUT_DIR, f"params_{ds}.json")) as f:
        params = json.load(f)
    rows = []
    for kind in KINDS:
        sid = sorted(s for s in data if manifest[s]["mask_kind"] == kind)[0]
        masked = np.array(data[sid]["masked"], dtype=np.float64)
        mean, std = predict(masked, params[kind])
        rows.append((kind, sid, masked, mean, std))
    fig, axes = plt.subplots(len(rows), 3, figsize=(9, 3 * len(rows)))
    cmap = plt.get_cmap("gray" if ds == "stem" else "afmhot").copy()
    cmap.set_bad("#2b8cbe")
    for r, (kind, sid, masked, mean, std) in enumerate(rows):
        lo, hi = np.nanpercentile(masked, [1, 99])
        axes[r][0].imshow(masked, cmap=cmap, vmin=lo, vmax=hi)
        axes[r][0].set_title(f"input ({kind}, blue = missing)", fontsize=8)
        axes[r][1].imshow(mean, cmap=cmap, vmin=lo, vmax=hi)
        axes[r][1].set_title("filled (mean)", fontsize=8)
        im = axes[r][2].imshow(np.where(np.isnan(masked), std, np.nan), cmap="viridis")
        axes[r][2].set_title("uncertainty (std) on filled pixels", fontsize=8)
        fig.colorbar(im, ax=axes[r][2], fraction=0.046)
        for a in axes[r]:
            a.axis("off")
    fig.suptitle(f"TRUST-SCAN example: {ds}", fontsize=11)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"example_{ds}.png")
    fig.savefig(out, dpi=130)
    print("guardado", out)


if __name__ == "__main__":
    for ds in [a for a in sys.argv[1:] if a in DATASETS] or ["afm_height", "stem"]:
        one(ds)

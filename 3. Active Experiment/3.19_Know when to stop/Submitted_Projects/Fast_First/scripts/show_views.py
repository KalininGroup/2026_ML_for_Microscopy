"""Show the 4 recorded views and the reference mask for a few regions.

Usage (from the repository root):
    python scripts/show_views.py --rois AsCast_Detail_Nital Q980_0h_WC_Detail_Nital
    python scripts/show_views.py            # one Detail_Nital region per specimen

Writes one PNG per region to results/views/. Each figure also prints the
carbide fraction of the reference mask, so you can compare by eye.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VIEWS = ["bse_low", "bse_high", "se_low", "se_high"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--output", type=Path, default=Path("results/views"))
    p.add_argument("--rois", nargs="*", help="region names from index.json")
    args = p.parse_args()

    regions = json.loads((args.data / "index.json").read_text())["regions"]
    by_name = {r["roi"]: r for r in regions}
    if args.rois:
        names = args.rois
    else:
        names, seen = [], set()
        for r in regions:
            if r["specimen"] not in seen and r["roi"].endswith("Detail_Nital"):
                names.append(r["roi"])
                seen.add(r["specimen"])

    args.output.mkdir(parents=True, exist_ok=True)
    for name in names:
        region = by_name[name]
        label = np.load(args.data / "labels" / f"{name}.npy")
        carbide = label.astype(bool)
        fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
        for ax, view in zip(axes, VIEWS):
            image = np.load(args.data / "images" / f"{name}__{view}.npy")
            dwell_us = region["views"][view]["dwell_s"] * 1e6
            ax.imshow(image, cmap="gray")
            ax.set_title(f"{view}  (dwell {dwell_us:g} us)")
            ax.axis("off")
        axes[4].imshow(carbide, cmap="magma")
        axes[4].set_title(f"reference mask: {100 * carbide.mean():.1f}% carbide")
        axes[4].axis("off")
        fig.suptitle(f"{name}  (specimen {region['specimen']})")
        fig.tight_layout()
        out = args.output / f"{name}.png"
        fig.savefig(out, dpi=80)
        plt.close(fig)
        print(f"{name}: reference carbide {100 * carbide.mean():.1f}% -> {out}")


if __name__ == "__main__":
    main()

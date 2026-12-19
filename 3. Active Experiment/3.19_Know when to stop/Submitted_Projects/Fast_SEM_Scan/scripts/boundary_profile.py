"""Image and label diagnostic: what the carbide edge looks like, and how much the boundary matters.

For each of the 12 regions (standard 1024 crops, all specimens), using images and the
official labels only (no model output):
  1. mean intensity of bse_high and se_high against signed distance to the label edge
     (negative = inside the carbide label), in micrometres, as mean grey level (0-255);
  2. how far the carbide fraction moves if every label boundary shifts by 0.1, 0.2 or
     0.4 micrometres (erode / dilate).
Pixel sizes (Helios NanoLab, data/raw/Metadata_All_Samples.xlsx): Detail 19.2 nm, Overview 104.2 nm.
Writes results/boundary/boundary_profiles.png, results/boundary/fraction_sensitivity.csv and summary.md.
A diagnostic of the labels and images; it fits nothing and chooses no setting.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "boundary"
PIXEL_NM = {"Detail": 19.2, "Overview": 104.2}
SPECIMENS = ["AsCast", "Q980_0h_WC", "Q980_9h_AC"]
KINDS = [("Detail", "Nital"), ("Detail", "Vilella"), ("Overview", "Nital"), ("Overview", "Vilella")]
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
BSE, SE = "#257de0", "#f47230"
RANGE_UM = 0.8


def signed_distance(label):
    inside = ndi.distance_transform_edt(label)
    outside = ndi.distance_transform_edt(~label)
    return np.where(label, -np.ceil(inside - 0.5), np.ceil(outside - 0.5)).astype(int)


def profile(img, sd, px_um):
    """Mean grey level (0-255) per signed-distance bin; bins with no pixels are dropped."""
    steps = np.arange(-int(RANGE_UM / px_um), int(RANGE_UM / px_um) + 1)
    vals = np.array([img[sd == d].mean() if (sd == d).any() else np.nan for d in steps])
    keep = np.isfinite(vals)
    return steps[keep] * px_um, vals[keep]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5), sharey=False)
    for i, spec in enumerate(SPECIMENS):
        for j, (kind, etch) in enumerate(KINDS):
            roi = f"{spec}_{kind}_{etch}"
            label = np.load(DATA / "labels" / f"{roi}.npy").astype(bool)
            px_um = PIXEL_NM[kind] / 1000
            sd = signed_distance(label)
            ax = axes[i, j]
            for view, colour in (("bse_high", BSE), ("se_high", SE)):
                img = np.load(DATA / "images" / f"{roi}__{view}.npy").astype(float)
                x, y = profile(img, sd, px_um)
                ax.plot(x, y, color=colour, lw=2, label=view.replace("_high", " (slow)").upper())
            ax.axvline(0, color=TEXT2, lw=1, ls=(0, (4, 3)))
            ax.set_ylim(0, 255)
            ax.yaxis.grid(True, color=GRID, lw=0.6)
            ax.set_title(roi.replace("_", " "), fontsize=9, color=TEXT)
            ax.set_xlim(-RANGE_UM, RANGE_UM)
            ax.tick_params(labelsize=8, colors=TEXT2)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 2:
                ax.set_xlabel("distance from label edge (µm), carbide ← | → matrix", fontsize=8, color=TEXT2)
            if j == 0:
                ax.set_ylabel("mean grey level (0-255)", fontsize=8, color=TEXT2)

            frac = label.mean() * 100
            inside = ndi.distance_transform_edt(label)
            outside = ndi.distance_transform_edt(~label)
            rec = {"roi": roi, "specimen": spec, "kind": kind, "etchant": etch, "fraction_pp": round(frac, 2)}
            for um in (0.1, 0.2, 0.4):
                k = um / px_um
                rec[f"erode_{um}um_pp"] = round(-(label & (inside <= k)).mean() * 100, 2)
                rec[f"dilate_{um}um_pp"] = round(((~label) & (outside <= k)).mean() * 100, 2)
            rows.append(rec)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle("Image intensity across the labelled carbide edge (dashed line), slow scans, all 12 regions",
                 x=0.06, ha="left", fontsize=11, color=TEXT, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(OUT / "boundary_profiles.png", dpi=130)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fraction_sensitivity.csv", index=False)
    lines = ["# Boundary diagnostic (labels and images only)", "",
             "Fraction change (pp) if every label boundary moves by the given distance. "
             "Negative = erode (boundary moves into the carbide), positive = dilate.", "",
             "| Region | Fraction (%) | ±0.1 µm | ±0.2 µm | ±0.4 µm |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['roi']} | {r['fraction_pp']:.1f} | "
                     + " | ".join(f"{r[f'erode_{u}um_pp']:+.1f} / {r[f'dilate_{u}um_pp']:+.1f}" for u in (0.1, 0.2, 0.4))
                     + " |")
    lines += ["", "Figure: `boundary_profiles.png` (mean grey level against signed distance to the label edge). "
              "Overview pixels are 0.104 µm, so a 0.1 µm shift is under one pixel there (shown as 0)."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Table behind the "dark band at the carbide edge" statement.

For each of the 12 regions, the mean slow-BSE grey level against signed distance to the
official label edge (the same profile as scripts/boundary_profile.py), summarised as:
  - plateau_carbide: mean of the profile from -0.8 to -0.5 um (inside the carbide label)
  - plateau_matrix:  mean of the profile from +0.5 to +0.8 um (outside it)
  - minimum within -0.4 to +0.4 um of the edge, its position, and
  - dip depth = (lower plateau) - (minimum), in grey levels (0-255); negative or zero = no dip.
  - width: span of the profile below the midpoint between the minimum and the lower plateau, in um.
Labels and images only; no model output. Overview pixels (0.104 um) are too coarse to resolve
a band of 0.2-0.4 um, so their numbers are reported but not read as evidence either way.
Writes results/boundary/dip_table.csv and dip_table.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from boundary_profile import DATA, KINDS, OUT, PIXEL_NM, SPECIMENS, profile, signed_distance  # noqa: E402


def summarise(x, y):
    def mean_in(lo, hi):
        m = (x >= lo) & (x <= hi)
        return float(y[m].mean()) if m.any() else float("nan")

    p_in, p_out = mean_in(-0.8, -0.5), mean_in(0.5, 0.8)
    win = (x >= -0.4) & (x <= 0.4)
    i = np.argmin(np.where(win, y, np.inf))
    y_min, x_min = float(y[i]), float(x[i])
    lower = min(p_in, p_out)
    depth = lower - y_min
    width = float("nan")
    if depth > 0:
        half = y_min + depth / 2
        below = np.where(y <= half)[0]
        # contiguous run around the minimum
        lo = hi = i
        while lo - 1 in below:
            lo -= 1
        while hi + 1 in below:
            hi += 1
        width = float(x[hi] - x[lo])
    return p_in, p_out, y_min, x_min, depth, width


def main():
    rows = []
    for spec in SPECIMENS:
        for kind, etch in KINDS:
            roi = f"{spec}_{kind}_{etch}"
            label = np.load(DATA / "labels" / f"{roi}.npy").astype(bool)
            img = np.load(DATA / "images" / f"{roi}__bse_high.npy").astype(float)
            px_um = PIXEL_NM[kind] / 1000
            x, y = profile(img, signed_distance(label), px_um)
            p_in, p_out, y_min, x_min, depth, width = summarise(x, y)
            rows.append({"roi": roi, "kind": kind, "pixel_um": px_um, "plateau_carbide": round(p_in, 1),
                         "plateau_matrix": round(p_out, 1), "minimum": round(y_min, 1),
                         "minimum_at_um": round(x_min, 3), "dip_depth": round(depth, 1),
                         "dip_width_um": round(width, 3) if np.isfinite(width) else None})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dip_table.csv", index=False)
    lines = ["# Dark band at the carbide edge: slow BSE profile summary (labels and images only)", "",
             "Mean slow-BSE grey level (0-255) against signed distance to the official label edge "
             "(negative = inside the carbide label); same profiles as `boundary_profiles.png`. "
             "Dip depth = lower plateau minus the minimum within ±0.4 µm of the edge.", "",
             "| Region | Pixel (µm) | Carbide plateau | Matrix plateau | Minimum (at µm) | Dip depth | Dip width (µm) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        w = "" if r["dip_width_um"] is None else f"{r['dip_width_um']:.2f}"
        lines.append(f"| {r['roi']} | {r['pixel_um']:.4f} | {r['plateau_carbide']:.0f} | {r['plateau_matrix']:.0f} | "
                     f"{r['minimum']:.0f} ({r['minimum_at_um']:+.2f}) | {r['dip_depth']:.0f} | {w} |")
    det = df[df.kind == "Detail"]
    lines += ["", f"Detail fields (19.2 nm pixels), dip depth in grey levels: "
              + ", ".join(f"{r.roi} {r.dip_depth:.0f}" for r in det.itertuples()) + ".",
              "Overview fields (104 nm pixels) cannot resolve a 0.2-0.4 µm band; their rows are shown for completeness."]
    (OUT / "dip_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Look at the onset line of sparse-scene scans: what does the tip change do to the image there?

Run from the repo root: python results/track_a/a5_onset_look.py   -> results/track_a/a5_onset_<scan>.png
Per scan: the image around the onset, the true change (ideal image with the changing tip minus the ideal image
with the clean tip), and the line-to-line first and second difference of the measured image.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # noqa: F401  first: sets the DLL folder

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from copilot.features.build import load
from copilot.official import datasets

HALF = 40

if __name__ == "__main__":
    F, vis, labels = load("tune_sparse")
    _, tips, twin = datasets._sim()
    picked = []
    for cls in (2, 3, 4, 1):
        for kind in ("sparse_blobs", "sparse_mixed"):
            for i, lab in enumerate(labels):
                if (lab["degradation_class"] == cls and lab["sample_category"] == kind and vis[i].max() > 1.0
                        and 200 < lab["onset_line"] < 800):
                    picked.append(i)
                    break
    for i in picked:
        lab = labels[i]
        scan = datasets.generate(lab)
        px, y0 = lab["pixel_size_nm"], lab["onset_line"]
        clean = twin.dilate_rows(scan["true_surface"], tips.tip_schedule("clean", -1), px)
        schedule = tips.tip_schedule(tips.CLASSES[lab["degradation_class"]], y0, **lab["tip_params"])
        offset = np.array([s.z_offset_nm for s in schedule])[:, None]
        change = scan["ideal"].astype(np.float64) - offset - clean
        t, r = scan["height_trace"].astype(np.float64), scan["height_retrace"].astype(np.float64)
        z = np.minimum(t, r + np.median(t - r, axis=1, keepdims=True))
        z = z - np.median(z, axis=1, keepdims=True)
        d1 = np.diff(z, axis=0, prepend=z[:1])
        d2 = np.diff(d1, axis=0, prepend=d1[:1])
        rows = slice(y0 - HALF, y0 + HALF)
        ext = (0, z.shape[1], y0 + HALF, y0 - HALF)
        fig, ax = plt.subplots(1, 5, figsize=(24, 4.5))
        lim = np.abs(change[rows]).max()
        for a, img, title, kw in (
                (ax[0], z[rows], "measured, line median removed", dict(cmap="afmhot")),
                (ax[1], change[rows], f"true change by the tip (max {lim:.1f} nm)",
                 dict(cmap="RdBu_r", vmin=-lim, vmax=lim)),
                (ax[2], d1[rows], "line minus previous line", dict(cmap="RdBu_r", vmin=-lim, vmax=lim)),
                (ax[3], d2[rows], "second difference", dict(cmap="RdBu_r", vmin=-lim, vmax=lim))):
            a.imshow(img, aspect="auto", extent=ext, **kw)
            a.axhline(y0, color="lime", lw=0.6)
            a.set_title(title, fontsize=9)
        for dy, c in ((-2, "0.6"), (-1, "k"), (0, "r"), (1, "orange")):
            ax[4].plot(z[y0 + dy], color=c, lw=0.8, label=f"line onset{dy:+d}")
        ax[4].legend(fontsize=7)
        ax[4].set_title("profiles around the onset", fontsize=9)
        fig.suptitle(f"{lab['scan_id']}: class {lab['degradation_class']} {tips.CLASSES[lab['degradation_class']]}, "
                     f"{lab['sample_category']}, {px:g} nm/px, onset {y0}, tip {lab['tip_params']}", fontsize=8)
        fig.tight_layout()
        out = Path(__file__).with_name(f"a5_onset_{lab['scan_id']}.png")
        fig.savefig(out, dpi=60)
        plt.close(fig)
        row = np.abs(change).max(axis=1)
        print(f"{lab['scan_id']} class {lab['degradation_class']} {lab['sample_category']} {px:g} nm/px onset {y0}: "
              f"true change at onset..+3 = {np.round(row[y0:y0 + 4], 2).tolist()} nm, max {row.max():.1f}; "
              f"sigma {F[i, y0, 0]:.2f}; -> {out.name}")

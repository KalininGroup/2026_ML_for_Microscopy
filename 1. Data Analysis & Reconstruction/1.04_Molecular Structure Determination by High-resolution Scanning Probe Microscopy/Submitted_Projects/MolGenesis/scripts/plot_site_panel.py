"""Plot one balanced comparison from the verified archives, including local height slices."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from index_site_batches import DATA, read_csv
from molgenesis.site_patches import site_grid, THREE_HEIGHTS
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np


def plot(root, batch=4, panel=0):
    name = f"MolGenesis_complex_{batch:03d}"
    folder = root / "index" / name
    labels = read_csv(folder / "site_labels.csv")
    order = ("H", "CH3", "OH", "NH2", "CH2CH3", "COOH", "OCH3", "CHO")
    titles = ("H", "CH₃", "OH", "NH₂", "CH₂CH₃", "COOH", "OCH₃", "CHO")
    indices = [next(i for i, r in enumerate(labels) if r["panel_id"] == f"b{batch:03d}p{panel:02d}"
                    and r["site_group"] == group and r["variant"] == "base") for group in order]
    rows = [labels[i] for i in indices]
    with np.load(folder / "patches.npz", allow_pickle=False) as data:
        patches = data["clean_hz"][indices]
    with ZipFile(root / (name + ".zip")) as z:
        full = [np.load(BytesIO(z.read(f"{name}/{r['sample_id']}/df_clean.npy")), allow_pickle=False)[0]
                for r in rows]
    fig, grid = plt.subplots(4, 8, figsize=(15.4, 8.6))
    fig.subplots_adjust(left=.11, right=.987, bottom=.08, top=.825, wspace=.045, hspace=.12)
    dark, teal = "#162c40", "#00746d"
    fig.text(.017, .94, f"{rows[0]['core'].title()}   /   Site {rows[0]['site_index']}   /   Eight matched substituents",
             weight="bold", fontsize=20, color=dark)
    fig.text(.017, .895, "Simulated CO HR-AFM   •   Raw Δf in Hz   •   Shared grayscale within each row   •   "
             "Local patches point outward to the right", color=teal, fontsize=12)
    layers = [full] + [patches[:, k] for k in THREE_HEIGHTS]
    for j, images in enumerate(layers):
        lo, hi = min(x.min() for x in images), max(x.max() for x in images)
        for i, (ax, x) in enumerate(zip(grid[j], images)):
            ax.imshow(x, origin="lower", cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_axis_off()
            if j == 0:
                pix, _ = site_grid(rows[i], x.shape)
                corners = pix[:, [0, 0, -1, -1], [0, -1, -1, 0]][::-1].T
                ax.add_patch(Polygon(corners, fill=False, lw=1.2, edgecolor="#4df1d5"))
                ax.set_title(titles[i], color=dark, fontsize=13, weight="bold", pad=7)
            if not i:
                y = ax.get_position().y0 + ax.get_position().height*.5
                label = "Full scan" if not j else "Local site"
                z = 6.8 + .1 * (THREE_HEIGHTS[j-1] if j else 0)
                fig.text(.017, y+.014, label, fontsize=11, color=dark, weight="bold")
                fig.text(.017, y-.011, f"{z:.1f} Å", fontsize=11, color=teal)
                fig.text(.017, y-.037, f"{lo:.2f} to {hi:.2f} Hz", fontsize=8.5, color=dark)
    fig.text(.017, .028, f"MolGenesis   /   Batch {batch:03d}   /   Panel {panel:02d}      "
             "The turquoise box shows the common H-reference crop. Each patch is 28 × 28 pixels at 0.18 Å per pixel.",
             color=dark, fontsize=10)
    path = root / f"panel_{batch:03d}_{panel:02d}.png"
    fig.savefig(path, dpi=105, facecolor="white")
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA / "MolGenesis_site_run")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--panel", type=int, default=0, choices=range(10))
    args = parser.parse_args()
    plot(args.root, args.batch, args.panel)

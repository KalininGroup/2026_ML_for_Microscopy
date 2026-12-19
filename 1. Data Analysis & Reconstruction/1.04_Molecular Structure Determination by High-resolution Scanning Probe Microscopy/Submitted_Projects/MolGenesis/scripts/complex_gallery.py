"""Export small, tracked gallery files from validated comparison archives."""
import csv
import shutil
from pathlib import Path

from generate_complex_batch import ROOT, batch_path
import matplotlib.pyplot as plt
import numpy as np


def perylene_matrix(root: Path):
    groups = ["OH", "NH2", "CH3", "CH2CH3", "COOH", "OCH3", "CHO"]
    labels = ["OH", "NH₂", "CH₃", "Et", "COOH", "OCH₃", "CHO"]
    fig, grid = plt.subplots(7, 7, figsize=(11, 12))
    fig.subplots_adjust(left=.1, right=.985, bottom=.08, top=.89, hspace=.04, wspace=.04)
    fig.text(.10, .96, "Perylene   /   49 side-group pairs", fontsize=21, weight="bold", color="#163047")
    fig.text(.10, .932, "Rows vary site 2    ·    Columns vary site 11    ·    Closest support height 6.8 Å",
             fontsize=12, color="#146862")
    for i, a in enumerate(groups):
        for j, b in enumerate(groups):
            ax = grid[i, j]
            layer = np.load(root / f"perylene_{a}_i2_{b}_i11_base" / "df_clean.npy", mmap_mode="r")[0]
            image = ax.imshow(layer, origin="lower", cmap="gray", interpolation="nearest",
                              vmin=-4, vmax=8, extent=(-11.52, 11.52, -11.52, 11.52))
            ax.set(xlim=(-9, 9), ylim=(-9, 9))
            ax.axis("off")
            if i == 0:
                ax.set_title(labels[j], weight="bold", color="#163047")
            if j == 0:
                ax.text(-.06, .5, labels[i], ha="right", va="center", transform=ax.transAxes,
                        fontsize=11, weight="bold", color="#163047")
    fig.colorbar(image, cax=fig.add_axes([.1, .045, .28, .012]), orientation="horizontal", extend="both")
    fig.text(.42, .044, "Δf (Hz)   ·   Common display limits   ·   Central 18 × 18 Å", color="#163047")
    fig.savefig(ROOT / "figures" / "perylene_matrix.png", dpi=150)
    plt.close(fig)


def gallery(n, title, guide):
    root = batch_path(n)
    code = f"{n:03d}"
    prefix = f"complex_{code}"
    with (root / "manifest.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 100:
        raise ValueError(f"Incomplete manifest for {root}")
    shutil.copyfile(root / "manifest.csv", ROOT / "docs" / f"{prefix}_manifest.csv")
    shutil.copyfile(root / "overview.png", ROOT / "figures" / f"{prefix}_overview.png")
    links = []
    for page in range(1, 11):
        name = f"{prefix}_{page:02d}.png"
        shutil.copyfile(root / "gallery" / f"{page:02d}.png", ROOT / "figures" / name)
        links.append(f"[{page*10-9:03d}–{page*10:03d}](../figures/{name})")
    parts = [
        f"# {title} · Batch {code}",
        f"[Download and checksum](https://github.com/Molgenesis/molgenesis-hackathon/releases/tag/afm-complex-{code})"
        f" · [Loading guide]({guide}.md) · [Manifest]({prefix}_manifest.csv)",
        "## All 100 scans", " · ".join(links),
        "Each sheet compares raw Δf, the same plane with synthetic noise, the known heavy-atom target "
        "and the projected molecular graph. White bars span 5 Å. Orange dots mark small-ring centers. "
        "Each row uses its own grayscale range. Group repeated observations by `mol_id` for evaluation.",
    ]
    if n == 3:
        perylene_matrix(root)
        parts += ["## Compare two side groups",
                  "Read across a row to change the substituent at site 11. Read down a column to change site 2. "
                  "The matrix uses one height and one display range. Raw arrays retain the full field and unscaled Hz.",
                  "![Matched perylene substituents](../figures/perylene_matrix.png)"]
    parts += ["## Examples", f"![Selected molecular projections](../figures/{prefix}_overview.png)"]
    (ROOT / "docs" / f"gallery_{code}.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    gallery(2, "Matched comparisons", "matched_batch")
    gallery(3, "Perylene side groups", "perylene_batch")

"""Overview of the scan images track A works with: our lists (analytic, sparse) and the official scans.

Run from the repo root: python results/track_a/image_overview.py   -> results/track_a/image_overview.png
Shown: the measured trace image, each line minus its median. Counts are printed.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # first: sets the DLL folder

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from copilot.official import datasets
from copilot.official.sparse import SPARSE_KINDS

CLASS = ("clean", "gradual blunting", "abrupt fracture", "double tip", "debris pickup")


def show(ax, image: np.ndarray, title: str, onset: int = -1) -> None:
    img = image - np.median(image, axis=1, keepdims=True)
    ax.imshow(img, cmap="afmhot", vmin=np.quantile(img, 0.01), vmax=np.quantile(img, 0.995))
    if onset >= 0:
        ax.axhline(onset, color="cyan", lw=1)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])


def ours(name: str, i: int) -> tuple[np.ndarray, dict]:
    lab = datasets.label(name, i)
    return datasets.generate(lab)["height_trace"], lab


if __name__ == "__main__":
    surfaces, _, _ = datasets._sim()
    kinds = surfaces.SURFACE_KINDS
    fig, axes = plt.subplots(6, 6, figsize=(19, 20))
    for ax in axes.ravel():
        ax.axis("off")

    def cell(r, c):
        axes[r, c].axis("on")
        return axes[r, c]

    for k, kind in enumerate(kinds):  # list "train": class i % 5, pixel size (i // 5) % 2, kind (i // 10) % 6
        for row, off in ((0, 0), (1, 5)):
            img, lab = ours("train", 10 * k + off)
            show(cell(row, k), img, f"ours analytic: {kind}, {lab['pixel_size_nm']:g} nm/px, clean")
    for k, kind in enumerate(SPARSE_KINDS):
        for row, off in ((2, 0), (3, 5)):
            img, lab = ours("train_sparse", 10 * k + off)
            show(cell(row, k), img, f"ours sparse: {kind[7:]}, {lab['pixel_size_nm']:g} nm/px, clean")
    entries = [e for s in ("train", "val") for e in scoring.load_entries(s)]
    groups: dict[tuple, list] = {}
    for e in entries:
        lab = e["labels"]
        if lab["sample_source"] != "analytic":
            groups.setdefault((lab["sample_source"], lab["sample_category"]), []).append(e)
    for c, (key, es) in enumerate(sorted(groups.items())[:6]):
        e = min(es, key=lambda e: e["labels"]["degradation_class"])  # a clean one if there is one
        lab = e["labels"]
        show(cell(4, c), scoring.load_scan(e)[0], f"official {key[0]}: {key[1]}, {lab['pixel_size_nm']:g} nm/px, "
             f"{CLASS[lab['degradation_class']]}", lab["onset_line"])
    for c in range(5):  # the five classes on one kind (beads, 1 nm/px); cyan line = onset
        img, lab = ours("train", c)
        show(cell(5, c), img, f"class {c}: {CLASS[c]} (beads, 1 nm/px)", lab["onset_line"])
    axes[5, 5].axis("on")
    axes[5, 5].set_xticks([]), axes[5, 5].set_yticks([])
    axes[5, 5].text(0.05, 0.5, "rows 1-2: our analytic lists\nrows 3-4: our sparse lists\nrow 5: official scans "
                    "that are\n  not analytic\nrow 6: the five tip classes\n\ncyan line: onset of the\n  tip change",
                    fontsize=10, va="center")
    fig.tight_layout()
    out = Path(__file__).with_name("image_overview.png")
    fig.savefig(out, dpi=55)
    print(f"wrote {out}")

    print("\nour lists (scans with measurements built / length of the list):")
    from copilot.features.build import load
    for name, spec in datasets.LISTS.items():
        try:
            built = len(load(name)[2])
        except FileNotFoundError:
            built = 0
        print(f"  {name}: {built} / {spec['n']}, classes {spec['classes']}, "
              f"kinds {', '.join(spec.get('kinds', kinds))}")
    print("official scans (source, category): train / val")
    count = Counter((e["labels"]["split"], e["labels"]["sample_source"], e["labels"]["sample_category"])
                    for e in entries)
    for src, cat in sorted({k[1:] for k in count}):
        print(f"  {src}, {cat}: {count[('train', src, cat)]} / {count[('val', src, cat)]}")

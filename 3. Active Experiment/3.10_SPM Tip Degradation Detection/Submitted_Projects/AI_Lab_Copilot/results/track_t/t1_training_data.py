"""Track T figures: what the tip network trains on.

    conda run -n microhack python results/track_t/t1_training_data.py        (from the repo root)

Reads the built training windows (`copilot.learned.data`, lists train + train_sparse) and writes next to this script:
  t1_training_examples.png  per damage class one window at 1 nm/px and one at 5 nm/px (drawn at random with a fixed
                            seed, among windows after the tip change), with surface kind and the true tip label
  t1_training_mix.png       windows per class (tip unchanged / after the change), relief and radius distributions
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from copilot.contracts import CLASSES                                     # noqa: E402
from copilot.learned import data                                          # noqa: E402
from copilot.learned.tipnet import KERNEL_HALF, packed_to_render, render  # noqa: E402
from copilot.official import datasets                                     # noqa: E402

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})
LISTS = ("train", "train_sparse")


def examples(paths, m):
    rng = np.random.default_rng(0)
    hy, hx = KERNEL_HALF
    fig, axes = plt.subplots(5, 4, figsize=(14, 13.5), gridspec_kw={"width_ratios": [2.2, 1, 2.2, 1]})
    for c in range(5):
        for k, px in enumerate((1.0, 5.0)):
            sel = np.flatnonzero((m["cls"] == c) & (m["pixel"] == px) & (m["relief"] >= 5))
            j = int(rng.choice(sel))
            s, row = int(m["shard"][j]), int(m["row"][j])
            x = np.asarray(data.open_windows(paths[s])[row], np.float32)
            name = str(np.load(paths[s])["list"])
            lab = datasets.label(name, int(m["entry"][j]))
            ax_img, ax_tip = axes[c, 2 * k], axes[c, 2 * k + 1]
            ax_img.imshow(x[0], cmap="gray", aspect="auto")
            ax_img.set_xticks([]), ax_img.set_yticks([])
            line, onset = int(m["line"][j]), int(m["onset"][j])
            when = ("" if onset < 0 else f", change {onset - line} lines later" if line < onset
                    else f", change {line - onset} lines above the bottom")
            ax_img.set_title(f"{CLASSES[c].replace('_', ' ')} | {px:g} nm/px | {lab['sample_category']}{when}",
                             loc="left", fontsize=8, color=INK)
            tip = torch.tensor(m["tip"][j], dtype=torch.float32)[None]
            kern = render(*packed_to_render(tip), torch.tensor([px]))[0].numpy()
            rel = float(m["relief"][j])
            show = 30 if px == 1.0 else 12                  # half-width shown, px
            crop = (slice(hy - show, hy + show + 1), slice(hx - show, hx + show + 1))
            half_nm = (show + 0.5) * px
            ax_tip.imshow(np.maximum(kern, -rel)[crop], cmap="Blues", vmin=-rel, vmax=0,
                          extent=(-half_nm, half_nm, half_nm, -half_nm))
            ax_tip.set_title(f"true tip, R {m['radius'][j]:.1f} nm", loc="left", fontsize=8, color=INK)
    fig.suptitle("Training windows: 128 lines x 512 columns of trace (newest line at the bottom) and the tip label of "
                 "the newest line\n(one random window after the tip change per class and pixel size; tip shown down "
                 "to the depth the scene can reach, darker = higher)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "t1_training_examples.png", dpi=120)
    plt.close(fig)


def mix(m):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 3.8))
    damaged = m["onset"] >= 0
    before = np.array([((m["cls"] == 0) & (damaged if k else ~damaged)).sum() for k in (0, 1)])
    after = np.array([(m["cls"] == k).sum() for k in range(1, 5)])
    labels = ["clean\nscan", "before\nonset"] + [CLASSES[k].replace("_", "\n") for k in range(1, 5)]
    vals = np.concatenate([before, after]) / 1000
    colors = [ORANGE, ORANGE] + [BLUE] * 4
    a.bar(range(6), vals, color=colors, width=0.7)
    for i, v in enumerate(vals):
        a.text(i, v + 0.3, f"{v:.1f}k", ha="center", fontsize=8, color=INK)
    a.set_xticks(range(6), labels, fontsize=7)
    a.set_ylabel("windows (thousands)")
    a.set_title("Orange: tip unchanged (class 0)\nblue: after a tip change", loc="left",
                fontsize=8, color=MUTED)
    a.grid(axis="y", color=GRID)
    bins = np.linspace(0, 120, 49)
    for px, color in ((1.0, BLUE), (5.0, ORANGE)):
        b.hist(m["relief"][m["pixel"] == px], bins=bins, histtype="step", lw=2, color=color, label=f"{px:g} nm/px")
    b.set_xlabel("relief the newest stripe's tip can touch (nm)")
    b.set_ylabel("windows")
    b.legend()
    b.set_title(f"{(m['relief'] < 1).mean():.1%} of windows are flat (< 1 nm):\nnothing to see", loc="left",
                fontsize=8, color=MUTED)
    b.grid(axis="y", color=GRID)
    rbins = np.linspace(0, 42, 43)
    for k, color in ((1, BLUE), (2, ORANGE)):
        c.hist(m["radius"][m["cls"] == k], bins=rbins, histtype="step", lw=2, color=color,
               label=CLASSES[k].replace("_", " "))
    c.set_xlabel("effective tip radius after the change (nm)")
    c.set_ylabel("windows")
    c.legend()
    c.set_title("Double tip and debris keep the\nnominal 2 nm radius", loc="left", fontsize=8, color=MUTED)
    c.grid(axis="y", color=GRID)
    fig.suptitle(f"Training data mix: {len(m['cls'])} windows from {len(np.unique(m['shard'] * 10000 + m['entry']))}"
                 f" scans (lists train + train_sparse, 12 windows per scan)", x=0.01, ha="left", fontsize=10,
                 color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "t1_training_mix.png", dpi=130)
    plt.close(fig)


def main():
    paths = data.shards(LISTS)
    m = data.load_meta(paths)
    mix(m)
    examples(paths, m)
    print(f"{len(m['cls'])} windows; per class {np.bincount(m['cls'], minlength=5).tolist()}; "
          f"written t1_training_examples.png, t1_training_mix.png")


if __name__ == "__main__":
    main()

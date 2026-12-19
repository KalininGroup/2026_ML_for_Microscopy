"""Pipeline diagrams for the technical write-up (docs/figures/pipeline.png, docs/figures/evidence.png)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, INK2, ORANGE, BLUE, GREY = "#0b0b0b", "#5c5c5c", "#f47230", "#257de0", "#f2f4f6"
OUT = Path("docs/figures")


def box(ax, x, y, w, h, title, sub="", fc=GREY, ec="#c2c2c2", tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h * (0.62 if sub else 0.5), title, ha="center", va="center", fontsize=11.5,
            fontweight="bold", color=tc)
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=9.2, color=INK2 if tc == INK else tc,
                linespacing=1.25)


def arrow(ax, a, b, color="#9aa3ab", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.6,
                                 connectionstyle=f"arc3,rad={rad}"))


def pipeline():
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 13.3)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    # inputs
    box(ax, 0.2, 4.4, 2.2, 1.1, "High mag", "tomogram, 11 Å voxels\n68×552×552")
    box(ax, 0.2, 2.6, 2.2, 1.1, "Medium mag", "tomogram, 40 Å voxels\n150×1122×1122")
    # preprocessing
    box(ax, 3.0, 4.4, 2.3, 1.1, "Resample", "scale s₀ = 11/40\nanti-alias blur")
    box(ax, 3.0, 2.6, 2.3, 1.1, "Slab projection", "sum z 0–50\nband-pass filter")
    # evidence
    box(ax, 6.0, 3.5, 2.4, 1.1, "2D evidence maps", "intensity · membrane\n· MIND", fc="#fde3d6", ec=ORANGE)
    box(ax, 6.0, 1.8, 2.4, 1.1, "Fuse + pick", "mean of z-scores\nbest peak, margin", fc="#fde3d6", ec=ORANGE)
    # joint prior
    box(ax, 6.0, 5.1, 2.4, 0.95, "Shared geometry prior", "rotation 1.07°, scale ×1.035", fc="#dbe9fa", ec=BLUE)
    # 3D
    box(ax, 9.1, 3.5, 2.6, 1.1, "3D refinement", "7 parameters, Powell\nmax z(NCC)+z(NGF), ±3 vox")
    box(ax, 9.1, 1.8, 2.6, 1.1, "Stability restarts", "4 perturbed starts\ncorner distance")
    box(ax, 9.1, 0.15, 2.6, 1.1, "Reliability label", "NCC · margin · stability\nreliable / uncertain / unreliable", fc="#e2f5e5", ec="#0aac23")
    # global
    box(ax, 6.0, 0.15, 2.4, 1.1, "Global layout", "no area imaged twice\n(occupied-area exclusion)")
    # outputs
    box(ax, 12.0, 2.3, 1.15, 2.4, "", "")
    ax.text(12.57, 3.5, "4×4 matrix\naligned MRC\nmosaic\nreport", ha="center", va="center", fontsize=9, color=INK)

    arrow(ax, (2.4, 4.95), (3.0, 4.95))
    arrow(ax, (2.4, 3.15), (3.0, 3.15))
    arrow(ax, (5.3, 4.8), (6.0, 4.2))
    arrow(ax, (5.3, 3.2), (6.0, 3.8))
    arrow(ax, (7.2, 5.1), (7.2, 4.6), color=BLUE)
    arrow(ax, (7.2, 3.5), (7.2, 2.9))
    arrow(ax, (8.4, 2.35), (9.1, 3.8))
    arrow(ax, (8.4, 5.55), (9.9, 4.6), color=BLUE)
    arrow(ax, (10.4, 3.5), (10.4, 2.9))
    arrow(ax, (10.4, 1.8), (10.4, 1.25))
    arrow(ax, (9.1, 0.7), (8.4, 0.7))
    arrow(ax, (7.2, 1.25), (7.2, 1.8), color=INK2)
    arrow(ax, (11.7, 4.05), (12.0, 3.9))
    arrow(ax, (11.7, 0.7), (12.2, 2.3), rad=0.25)
    for x, t in [(1.3, "INPUT"), (4.15, "PREPARE"), (7.2, "WHERE? (2D)"), (10.4, "HOW EXACTLY? (3D)"), (12.57, "OUTPUT")]:
        ax.text(x, 6.05 if x != 7.2 else 6.15, t, ha="center", va="bottom", fontsize=10, color=INK2, fontweight="bold")
    fig.savefig(OUT / "pipeline.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chain():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    box(ax, 0.2, 0.7, 2.4, 1.2, "High mag", "11 Å · 14 tomograms")
    box(ax, 3.8, 0.7, 2.4, 1.2, "Medium mag", "40 Å · 1 tomogram")
    box(ax, 7.4, 0.7, 2.4, 1.2, "Low mag", "140 Å · 1 tomogram")
    arrow(ax, (2.6, 1.3), (3.8, 1.3), color=ORANGE)
    arrow(ax, (6.2, 1.3), (7.4, 1.3), color=BLUE)
    ax.text(3.2, 1.55, "M(h→m)\njoint fit", ha="center", va="bottom", fontsize=9.5, color=ORANGE)
    ax.text(6.8, 1.55, "M(m→l)\nfree fit", ha="center", va="bottom", fontsize=9.5, color=BLUE)
    ax.text(5.0, 0.25, "M(h→l) = M(m→l) · M(h→m)", ha="center", va="center", fontsize=11, color=INK)
    fig.savefig(OUT / "chain.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline()
    chain()
    print("wrote", OUT)

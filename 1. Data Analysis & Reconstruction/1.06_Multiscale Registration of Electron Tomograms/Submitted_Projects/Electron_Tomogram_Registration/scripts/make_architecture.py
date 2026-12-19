"""Architecture diagram for the key documentation (docs/figures/kd/architecture.png).

The story: 2D finds WHERE on the floor plan (x, y, rotation) by flattening both tomograms and searching
every position with the FFT; 3D then finds WHICH floor (depth) and the exact fit, and checks it.
Usage: python scripts/make_architecture.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = Path("docs/figures/kd/architecture.png")
INK, INK2 = "#1F2A36", "#5c5c5c"
ORANGE, ORANGE_BG = "#f47230", "#fff1e8"
BLUE, BLUE_BG = "#257de0", "#e8f1fc"
GREY, GREY_BG = "#6b7785", "#f1f3f5"
GREEN, GREEN_BG = "#0aac23", "#e6f6e9"
PURPLE, PURPLE_BG = "#7b3fbf", "#f3ecfb"


def box(ax, x, y, w, h, title, lines=(), ec=GREY, fc="white", num=None, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", ec=ec, fc=fc, lw=1.4))
    ty = y + h - 2.6
    if num is not None:
        ax.text(x + 1.6, ty, str(num), fontsize=fs, weight="bold", color=ec, va="center")
    ax.text(x + (4.2 if num is not None else 1.6), ty, title, fontsize=fs, weight="bold", color=INK, va="center")
    for i, t in enumerate(lines):
        ax.text(x + 1.6, ty - 3.0 - 2.55 * i, t, fontsize=7.8, color=INK2, va="center")


def arrow(ax, p, q, c=INK, rad=0.0, lw=1.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=c, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def prism(ax, x, y, w, h, d, fc, ec=INK, lw=1.0, alpha=1.0):
    """Simple oblique 3D box: front face w×h, depth offset d."""
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fc=fc, ec=ec, lw=lw, alpha=alpha))
    ax.add_patch(Polygon([(x, y + h), (x + w, y + h), (x + w + d, y + h + d * 0.6), (x + d, y + h + d * 0.6)],
                         fc=fc, ec=ec, lw=lw, alpha=alpha * 0.8))
    ax.add_patch(Polygon([(x + w, y), (x + w + d, y + d * 0.6), (x + w + d, y + h + d * 0.6), (x + w, y + h)],
                         fc=fc, ec=ec, lw=lw, alpha=alpha * 0.65))


def lane(ax, x, y, w, h, fc, ec, title, sub):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2", fc=fc, ec=ec, lw=1.2,
                                ls=(0, (4, 3))))
    ax.text(x + 2, y + h - 3.2, title, fontsize=11.5, weight="bold", color=ec, va="center")
    ax.text(x + 2, y + h - 6.6, sub, fontsize=8.3, color=INK2, va="center", style="italic")


def main():
    fig = plt.figure(figsize=(16, 8.6), dpi=170)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160); ax.set_ylim(-16, 70); ax.axis("off")

    # ---------------- inputs
    ax.text(1.5, 66.5, "INPUT", fontsize=10, weight="bold", color=INK2)
    prism(ax, 5, 52, 5, 2.2, 2, "#f6c9ad", ec=ORANGE)
    ax.text(2, 48.5, "High mag  ×14", fontsize=9, weight="bold", color=INK)
    ax.text(2, 46.0, "11 Å · 0.6 µm wide", fontsize=7.6, color=INK2)
    ax.text(2, 43.8, "= one small room", fontsize=7.6, color=INK2, style="italic")
    prism(ax, 1.5, 22, 13, 6, 4.5, "#d9dee4")
    for k in range(1, 3):
        ax.plot([1.5, 14.5], [22 + 2 * k, 22 + 2 * k], color="#9aa5b1", lw=0.6)
    ax.text(2, 19.0, "Medium mag  ×1", fontsize=9, weight="bold", color=INK)
    ax.text(2, 16.5, "40 Å · 4.5 µm wide", fontsize=7.6, color=INK2)
    ax.text(2, 14.3, "= the building", fontsize=7.6, color=INK2, style="italic")

    # ---------------- prepare
    ax.text(22, 66.5, "PREPARE", fontsize=10, weight="bold", color=INK2)
    box(ax, 21, 47, 20, 13, "Resample", ["shrink high mag ×0.275", "so 1 voxel = 40 Å in both"], num=1)
    box(ax, 21, 10, 20, 33, "Flatten", ["sum the specimen slices", "into one top-down image", "(no floor is chosen:", " depth comes in step 7)"],
        num=2)
    # icon: stack -> one image
    for k in range(4):
        ax.add_patch(Polygon([(24 + k * 0.0, 14 + k * 1.6), (31, 14 + k * 1.6), (33, 15.2 + k * 1.6), (26, 15.2 + k * 1.6)],
                             fc="#d9dee4", ec=INK, lw=0.7))
    arrow(ax, (33.6, 17.5), (35.4, 17.5), lw=1.2)
    ax.add_patch(Rectangle((35.8, 14.2), 4.4, 6.4, fc="#b9c1ca", ec=INK, lw=0.8))
    arrow(ax, (13, 53.5), (21, 53.5))
    arrow(ax, (19.5, 27), (21, 27))
    arrow(ax, (31, 47), (31, 43))

    # ---------------- 2D lane
    lane(ax, 44, 4, 52, 63, ORANGE_BG, ORANGE, "2D · WHERE on the floor plan?",
         "finds x, y and the in-plane rotation from the top-down images")
    box(ax, 46, 41.5, 23, 15.5, "Evidence maps", ["intensity", "membrane (ridge filter)", "MIND (local pattern)"],
        ec=ORANGE, num=3)
    for k, c in enumerate(("#8d8d8d", "#5b2a86", "#7fb800")):
        ax.add_patch(Rectangle((62 + 0 * k, 51.3 - 2.55 * k - 1), 2.2, 2.0, fc=c, ec="none"))
    box(ax, 71, 41.5, 23, 15.5, "FFT search", ["every (x, y) position at once,", "every angle in a ±3° window", "→ one score map per channel"],
        ec=ORANGE, num=4)
    box(ax, 71, 21.5, 23, 15.5, "Fuse + pick", ["mean of 3 z-scored maps", "top spot = (x, y, angle)", "Δ = lead over the rival"],
        ec=ORANGE, num=5)
    # top-view icon with the chosen spot
    ax.add_patch(Rectangle((48, 22.5), 13, 13, fc="#d9dee4", ec=INK, lw=0.8))
    ax.add_patch(Rectangle((54.5, 28.2), 2.4, 2.4, fc="#f6c9ad", ec=ORANGE, lw=1.4, angle=8))
    ax.text(54.5, 20.6, "top view: the spot", fontsize=7.4, color=INK2, ha="center")
    box(ax, 46, 6.5, 48, 11.5, "Shared geometry (all 14 tomograms)",
        ["one session → same rotation 1.07° and scale ×1.035; leave-one-out", "sets the ±3° angle window (fixed 3 wrong angles: 9 → 12 placed)"],
        ec=BLUE, fc=BLUE_BG, num=6)
    arrow(ax, (41, 30), (46, 47))
    arrow(ax, (69, 49), (71, 49))
    arrow(ax, (82.5, 41.5), (82.5, 37))
    arrow(ax, (71, 29), (61.4, 29), c=ORANGE)
    arrow(ax, (66.5, 18), (70.6, 44), c=BLUE, rad=-0.1)

    # ---------------- 3D lane
    lane(ax, 98, 4, 40, 63, GREY_BG, GREY, "3D · WHICH floor, and the exact fit?",
         "starts from the 2D spot; works on the full volumes")
    box(ax, 100, 41.5, 36, 15.5, "Depth scan", ["hold x, y, angle; slide the box", "up and down through the slab;", "best 3D score = the floor"],
        num="7a")
    # side-view icon: building with floors and the box moving
    ax.add_patch(Rectangle((125.5, 43.2), 9, 9.2, fc="#d9dee4", ec=INK, lw=0.8))
    for k in range(1, 4):
        ax.plot([125.5, 134.5], [43.2 + 2.3 * k] * 2, color="#9aa5b1", lw=0.6)
    ax.add_patch(Rectangle((128.4, 46.6), 3.2, 1.8, fc="#f6c9ad", ec=ORANGE, lw=1.2))
    arrow(ax, (133.2, 46.8), (133.2, 51.6), c=ORANGE, lw=1.0)
    arrow(ax, (133.2, 48.2), (133.2, 43.6), c=ORANGE, lw=1.0)
    box(ax, 100, 23.5, 36, 14, "Powell refinement", ["fine-tune 7 numbers: angle, 2 tilts,", "x, y, depth, scale; maximise",
                                                     "J = ½ z(patch NCC) + ½ z(NGF), outside ×½"], num="7b")
    box(ax, 100, 6.5, 17, 13, "Stability", ["4 nudged", "restarts must", "come back"], num=8)
    box(ax, 119, 6.5, 17, 13, "Label", ["NCC ≥ 0.2, Δ ≥ 4,", "spread ≤ 4 nm,", "CNN agrees"], ec=GREEN, fc=GREEN_BG, num=9)
    arrow(ax, (94, 29), (100, 49), rad=-0.2)
    arrow(ax, (94, 12), (100, 30), c=BLUE, rad=-0.15)
    arrow(ax, (118, 41.5), (118, 37.5))
    arrow(ax, (108.5, 23.5), (108.5, 19.5))
    arrow(ax, (117, 13), (119, 13))

    # ---------------- ML check (learned, never trained on high-mag data)
    ax.add_patch(FancyBboxPatch((21, -14), 115, 14, boxstyle="round,pad=0,rounding_size=1.2", ec=PURPLE, fc=PURPLE_BG, lw=1.6))
    ax.text(22.6, -2.9, "ML", fontsize=9.5, weight="bold", color=PURPLE, va="center")
    ax.text(27.5, -2.9, "Learned check · Siamese CNN (trained only on medium-mag data, never on a high-mag tomogram)",
            fontsize=9.5, weight="bold", color=INK, va="center")
    for i, t in enumerate(["looks at the same two top-down images on its own and picks its best spot",
                           "→ must land within 16 nm of the placed box, else reliable becomes uncertain (never moves a placement)",
                           "agrees on 14/14 real and 24/24 synthetic; on 0/28 tomograms that cannot match"]):
        ax.text(22.6, -5.9 - 2.55 * i, t, fontsize=7.8, color=INK2, va="center")
    # icon: two encoders -> one correlation map
    for k, yy in enumerate((-6.5, -11.0)):
        ax.add_patch(Polygon([(108, yy), (113, yy + 0.9), (113, yy + 2.6), (108, yy + 3.5)], fc="#dccbf2", ec=PURPLE, lw=0.9))
        arrow(ax, (113.4, yy + 1.75), (118.4, -6.0 if k == 0 else -8.2), c=PURPLE, lw=1.0)
    ax.add_patch(Rectangle((118.8, -9.6), 5.0, 5.0, fc="white", ec=PURPLE, lw=0.9))
    ax.plot([121.0], [-7.4], marker="o", ms=5, color=PURPLE)
    ax.text(121.3, -12.3, "its own best spot", fontsize=7.0, color=INK2, ha="center")
    ax.text(110.5, -12.6, "two encoders", fontsize=7.0, color=INK2, ha="center")
    arrow(ax, (31, 10), (31, 0), c=PURPLE)
    arrow(ax, (130, 0), (130, 6.5), c=PURPLE)

    # ---------------- outputs
    ax.text(141, 66.5, "OUTPUT", fontsize=10, weight="bold", color=INK2)
    box(ax, 140, 6.5, 19.5, 13, "4×4 transform", ["one per tomogram", "+ its label"], ec=INK, num=10)
    for y, t, l in ((47, "→ low mag", ["fit medium into low", "once, then chain"]),
                    (34, "3D paste", ["resampled MRC", "volumes, mosaic"]), (21.5, "2D views", ["footprints, cuts,", "overlays"])):
        box(ax, 143.5, y, 16, 10.5, t, l, ec=INK, fs=9)
    ax.plot([141.5, 141.5], [19.5, 52.25], color=INK, lw=1.4)
    for y in (26.75, 39.25, 52.25):
        arrow(ax, (141.5, y), (143.5, y), lw=1.4)
    arrow(ax, (136, 13), (140, 13))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

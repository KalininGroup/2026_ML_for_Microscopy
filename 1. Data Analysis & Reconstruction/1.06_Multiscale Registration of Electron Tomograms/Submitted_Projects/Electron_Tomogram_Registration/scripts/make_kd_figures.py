"""Figures for the rewritten key documentation (docs/figures/kd/): equation-free crops of the poster
figures and the input -> output overview. Needs only figures and results already in the repository."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

F = Path("docs/figures")
K = F / "kd"
INK, INK2 = "#1F2A36", "#5c5c5c"
GREEN, AMBER, RED, ORANGE, BLUE = "#0aac23", "#fbb315", "#dc3c3d", "#f47230", "#257de0"


def crop_frac(src, box, dst=None):
    im = Image.open(src).convert("RGB")
    W, H = im.size
    a, b, c, d = box
    out = im.crop((int(a * W), int(b * H), int(c * W), int(d * H)))
    if dst:
        out.save(dst)
    return out


def panels(src):
    """Image panels of a multi-panel figure, found as runs of mostly non-white columns."""
    g = np.asarray(Image.open(src).convert("L"))
    cols = np.where((g < 240).mean(0) > 0.5)[0]
    segs = np.split(cols, np.where(np.diff(cols) > 5)[0] + 1)
    im = Image.open(src).convert("RGB")
    out = []
    for s in segs:
        sub = g[:, s[0]:s[-1]]
        rows = np.where((sub < 240).mean(1) > 0.6)[0]
        out.append(im.crop((s[0], rows.min(), s[-1], rows.max())))
    return out


def crops():
    K.mkdir(parents=True, exist_ok=True)
    crop_frac(F / "poster_slab.png", (0, 0.24, 0.47, 1), K / "slab.png")
    crop_frac(F / "poster_membrane.png", (0, 0, 0.36, 1), K / "membrane.png")
    crop_frac(F / "poster_mind_ngf.png", (0.07, 0, 0.645, 0.36), K / "mind.png")
    crop_frac(F / "poster_mind_ngf.png", (0, 0.40, 0.50, 0.93), K / "ablation.png")
    crop_frac(F / "poster_mind_ngf.png", (0.50, 0.40, 1, 0.95), K / "ngfpeak.png")
    crop_frac(F / "poster_ncc.png", (0, 0, 1, 0.62), K / "ncc.png")
    crop_frac(F / "poster_jointfit.png", (0, 0, 1, 0.90), K / "jointfit.png")
    crop_frac(F / "poster_stability.png", (0, 0, 1, 0.90), K / "stability.png")
    crop_frac(F / "poster_occupied.png", (0, 0, 0.36, 1), K / "occupied.png")
    crop_frac(F / "poster_transform.png", (0.565, 0, 1, 0.80), K / "corner.png")
    fu = crop_frac(F / "poster_fusion.png", (0, 0, 1, 0.86))
    d = ImageDraw.Draw(fu)
    d.rectangle((1925, 0, 2420, 98), fill="white")
    d.text((1960, 40), "fused (mean of the three)", fill="black",
           font=ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 40))
    fu.save(K / "fusion.png")
    a, b = Image.open(K / "membrane.png").convert("RGB"), Image.open(K / "mind.png").convert("RGB")
    b = b.resize((int(b.width * a.height * 0.62 / b.height), int(a.height * 0.62)))
    c = Image.new("RGB", (a.width + 40 + b.width, a.height), "white")
    c.paste(a, (0, 0)); c.paste(b, (a.width + 40, (a.height - b.height) // 2))
    c.save(K / "evidence.png")


def stacked(img, n=2, off=18):
    """The image with n offset card outlines behind it (a stack of tomograms)."""
    img = img.copy()
    img.thumbnail((700, 700))
    w, h = img.size
    canvas = Image.new("RGB", (w + n * off, h + n * off), "white")
    d = ImageDraw.Draw(canvas)
    for j in range(n, 0, -1):
        d.rectangle((j * off, j * off, j * off + w - 1, j * off + h - 1), fill="white", outline="#9aa3ab", width=3)
    canvas.paste(img, (0, 0))
    return canvas


def title_y(ax, sub, fs=9):
    """Axes-fraction height just above a `sub` caption of fs-point lines drawn at y = 1.015."""
    h_pt = ax.get_position().height * ax.figure.get_figheight() * 72
    return 1.015 + ((sub.count("\n") + 1) * fs * 1.35 + 4) / h_pt


def tile(ax, img, title, sub, ec, border=True):
    ax.imshow(np.asarray(img))
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(ec), sp.set_linewidth(2.5 if border else 0)
    ax.text(0, title_y(ax, sub), title, transform=ax.transAxes, fontsize=12.5, fontweight="bold",
            color=INK, va="bottom")
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom", linespacing=1.3)


def io_overview():
    low = panels("results/low_frame/mosaic_preview.png")[0]
    med, _, high = panels(F / "zoom.png")
    seam = panels(F / "seam.png")[-1]
    foot = Image.open(F / "footprints.png").convert("RGB")
    r = json.loads(Path("results/joint_final_isonet/results.json").read_text())
    M = np.array(next(v for k, v in r.items() if "ts_003" in k)["matrix"])

    FW, FH = 17.0, 6.6
    fig = plt.figure(figsize=(FW, FH))
    sq = lambda x, y, w: fig.add_axes([x, y, w, w * FW / FH])
    fig.text(0.012, 0.94, "INPUT: what the project gives", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.565, 0.94, "OUTPUT: what the project asks for", fontsize=15, fontweight="bold", color=INK)
    specs = [(low, "Low mag  × 1", "140 Å/voxel · 982×1004×1004\nwhole field of view"),
             (med, "Medium mag  × 1", "40 Å/voxel · 150×1122×1122\nregion of interest"),
             (stacked(high), "High mag  × 14", "11 Å/voxel · 68×552×552 each\nfine detail, small areas")]
    for k, (img, t, sub) in enumerate(specs):
        tile(sq(0.012 + k * 0.165, 0.30, 0.15), img, t, sub, "#c2c2c2", border=k < 2)
    fig.text(0.012, 0.19, "Tasks:  (1) place each of the 14 high-mag tomograms inside the medium one (priority)\n"
             "             (2) place the medium tomogram inside the low-mag one (secondary)\n"
             "No fiducial markers and no stage coordinates: only the images themselves.",
             fontsize=11, color=INK, va="top", linespacing=1.6)
    fig.patches.append(FancyArrowPatch((0.497, 0.52), (0.553, 0.52), arrowstyle="simple,head_width=18,head_length=16",
                                       transform=fig.transFigure, color=ORANGE))
    fig.text(0.525, 0.585, "automated\nregistration", ha="center", fontsize=10.5, fontweight="bold", color=ORANGE)

    w = 0.128
    xs = [0.565, 0.565 + 0.148, 0.565 + 0.296]
    y1, y0 = 0.50, 0.04
    # 1 transforms
    ax = sq(xs[0], y1, w); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.04", fc="#f2f4f6", ec="#c2c2c2",
                                transform=ax.transAxes))
    ax.text(0, title_y(ax, "a\nb"), "(1) Transforms", transform=ax.transAxes, fontsize=12.5, fontweight="bold", color=INK, va="bottom")
    ax.text(0, 1.015, "4×4 matrix per tomogram\n(voxel and Å units)", transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    rows = "\n".join(" ".join(f"{v:6.3f}" for v in row[:3]) + f" {row[3]:6.1f}" for row in M)
    ax.text(0.5, 0.58, "ts_003 → medium:\n\n" + rows, family="monospace", fontsize=7.4, color=INK, va="center", ha="center")
    ax.text(0.5, 0.12, "rotation 1.1°\nscale 0.275 × 1.035", fontsize=8.5, color=INK2, ha="center", va="center")
    tile(sq(xs[1], y1, w), seam, "(2) Aligned 2D/3D", "high pasted into medium\n(resampled MRC volumes)", ORANGE)
    tile(sq(xs[2], y1, w), foot, "(3) Placement map", "all 14 footprints\nin the medium frame", "#c2c2c2")
    lowfoot = panels("results/low_frame/mosaic_preview.png")[2]
    tile(sq(xs[0], y0, w), lowfoot, "(4) Medium → low", "medium (blue) + 14 high-mag\nin the low-mag frame", BLUE)
    ax = fig.add_axes([xs[1] + 0.035, y0, w - 0.035, w * FW / FH])
    fin = json.loads(Path("results/joint_final_isonet/results.json").read_text())
    labs, col = ["reliable", "uncertain", "unreliable"], [GREEN, AMBER, RED]
    n = [sum(v["reliability"] == x for v in fin.values()) for x in labs]
    ax.barh(labs[::-1], n[::-1], color=col[::-1], height=0.6)
    for yy, v in enumerate(n[::-1]):
        ax.text(v + 0.25, yy, str(v), va="center", fontsize=11, color=INK)
    ax.set_xlim(0, 10); ax.set_xticks([]); ax.tick_params(labelsize=9.5, length=0)
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.text(-0.33, title_y(ax, "a\nb"), "(5) Reliability", transform=ax.transAxes, fontsize=12.5, fontweight="bold", color=INK, va="bottom")
    ax.text(-0.33, 1.015, "a label for every\ntomogram", transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    ax = sq(xs[2], y0, w); ax.axis("off")
    ax.text(0, title_y(ax, "a\nb"), "(6) Accuracy", transform=ax.transAxes, fontsize=12.5, fontweight="bold", color=INK, va="bottom")
    ax.text(0, 1.015, "error in nm\n(medium voxel = 4 nm)", transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    for k, (big, small) in enumerate([("0.4–1.8 nm", "reliable, across 3 reconstructions"),
                                      ("22 / 22", "reliable synthetic tests ≤ 2.4 nm"),
                                      ("28 / 28", "impossible tests flagged")]):
        ax.text(0.02, 0.86 - k * 0.33, big, fontsize=15, fontweight="bold", color=GREEN, transform=ax.transAxes, va="top")
        ax.text(0.02, 0.70 - k * 0.33, small, fontsize=8.6, color=INK2, transform=ax.transAxes, va="top")
    fig.savefig(K / "io_overview.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    crops()
    io_overview()
    print("wrote", sorted(p.name for p in K.glob("*.png")))

"""Figures for the README (paper style), the project summary and the video deck, in plain matplotlib
defaults. Writes docs/figures/paper/:

  fig1_data.png          medium tomogram, one region of it, and the high-mag tomogram of that region
  fig2_pipeline.png      the pipeline
  fig2_architecture.png  the pipeline with real data and the equation of every step
  fig3_footprints.png    the 14 placements on the medium tomogram, by label
  fig4_3d.png            the placements as 3D boxes over the medium image, and the depth range of each
  fig5_orthoslices.png   orthogonal cuts through one aligned pair
  fig6_benchmark.png     true error on the known-answer and harder benchmarks
  fig7_crossrec.png      placement change between reconstructions
  rotate3d.mp4           the 3D view turning (for the video)
  depth_sweep.mp4        a sweep down through one placement, slice by slice (for the video)

Usage: python scripts/make_paper_figures.py [--no-video]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
from matplotlib.patches import FancyArrowPatch, Patch, Polygon, Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).parent))
from make_3d_figures import EDGES, FACES, HIGH_SHAPE, MED_SHAPE, SPECIMEN_Z, load, ortho  # noqa: E402

from hackathon_alignment.align import corner_distance  # noqa: E402

OUT = Path("docs/figures/paper")
RES = Path("results/joint_final_isonet")
MEDIUM = "../data/isonet/data/medium_isonet/G04_L15_ts_014_40__00Apx_corrected_iter30.mrc"
HIGH_DIR = Path("../data/isonet/data/high_isonet")
LABELS = ["reliable", "uncertain", "unreliable"]
COLOR = {"reliable": "C2", "uncertain": "C1", "unreliable": "C3"}
DPI = 200


def norm(a, p=(1, 99)):
    lo, hi = np.percentile(a, p)
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


def flat(img, s):
    return norm(img - gaussian_filter(img, s))


def medium_projection():
    with mrcfile.mmap(MEDIUM, permissive=True) as m:
        return np.asarray(m.data[:SPECIMEN_Z], dtype=np.float32).mean(0)


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------------------------------------------
def fig_data(rows, proj, tomo="ts_003"):
    r = next(r for r in rows if r["short"] == tomo)
    C = r["C"]
    y0, y1, x0, x1 = C[:, 1].min(), C[:, 1].max(), C[:, 2].min(), C[:, 2].max()
    with mrcfile.open(HIGH_DIR / f"{r['name']}.mrc", permissive=True) as m:
        high = np.asarray(m.data, dtype=np.float32)
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
    ax[0].imshow(flat(proj, 40), cmap="gray")
    ax[0].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="C3", lw=1.5))
    ax[0].set_title("(a) Medium magnification, 4.5 µm")
    ax[1].imshow(flat(proj[int(y0):int(y1), int(x0):int(x1)], 10), cmap="gray")
    ax[1].set_title("(b) Red box in (a)")
    nz = high.shape[0]
    ax[2].imshow(flat(high[nz // 2 - 5:nz // 2 + 5].mean(0), 40), cmap="gray")
    ax[2].set_title(f"(c) High magnification ({tomo}), 0.6 µm")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    save(fig, "fig1_data.png")


# ---------------------------------------------------------------------------------------------------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(16.9, 4.4))
    ax.set_xlim(0, 16.9); ax.set_ylim(0, 4.4); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    def box(x, y, w, h, title, lines, fill="white", dashed=False):
        ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec="black", lw=1, ls="--" if dashed else "-"))
        ax.text(x + 0.1, y + h - 0.12, title, va="top", fontsize=10.5, weight="bold")
        ax.text(x + 0.1, y + h - 0.5, "\n".join(lines), va="top", fontsize=9, linespacing=1.5)

    def arrow(pts):
        for a, b in zip(pts[:-2], pts[1:-1]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color="black", lw=1)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=12, lw=1, color="black"))

    y, h, w, g = 2.15, 2.15, 2.1, 0.3
    xs = [0.1 + k * (w + g) for k in range(7)]
    content = [
        ("Input", ["14 high-mag tomograms", "11 Å voxels, 0.6 µm", "", "1 medium-mag tomogram", "40 Å voxels, 4.5 µm"]),
        ("1  Prepare", ["resample high-mag", "to 40 Å (×0.275)", "", "project both through", "the specimen slab"]),
        ("2  2D search", ["FFT masked NCC over", "all positions, ±3°", "", "intensity, membrane", "and MIND maps,", "z-scored and fused"]),
        ("3  Shared geometry", ["one rotation + scale", "for all 14 tomograms", "", "1.07° ± 0.17°", "×1.035 ± 0.003"]),
        ("4  3D refinement", ["depth sweep, then", "Powell, 7 parameters", "", "½ patch NCC + ½ NGF;", "overhang counts ½"]),
        ("5  Label", ["NCC ≥ 0.2", "2D margin ≥ 4 z", "4 restarts ≤ 4 nm", "CNN agrees ≤ 16 nm", "", "reliable / uncertain /", "unreliable"]),
        ("Output", ["4×4 transform each", "aligned 3D volumes", "mosaic", "chain to low mag"]),
    ]
    for x, (t, l) in zip(xs, content):
        box(x, y, w, h, t, l)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow([(a + w, y + h / 2), (b, y + h / 2)])
    lx, lw_ = xs[2], 2 * w + g
    box(lx, 0.1, lw_, 1.3, "Learned check (Siamese CNN)",
        ["trained on medium-mag data only;", "finds its own best 2D position,", "which must agree with the placement"], fill="0.92", dashed=True)
    arrow([(xs[1] + w / 2, y), (xs[1] + w / 2, 0.75), (lx, 0.75)])
    arrow([(lx + lw_, 0.75), (xs[5] + w / 2, 0.75), (xs[5] + w / 2, y)])
    save(fig, "fig2_pipeline.png")


def fig_pipeline_slide():
    """Two-row version of the pipeline for a 16:9 slide."""
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.9); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    def box(x, y, w, h, title, lines, fill="white", dashed=False):
        ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec="black", lw=1, ls="--" if dashed else "-"))
        ax.text(x + 0.08, y + h - 0.1, title, va="top", fontsize=10, weight="bold")
        ax.text(x + 0.08, y + h - 0.42, "\n".join(lines), va="top", fontsize=8.5, linespacing=1.4)

    def arrow(pts):
        for a, b in zip(pts[:-2], pts[1:-1]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color="black", lw=1)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=11, lw=1, color="black"))

    w, g, h = 2.2, 0.33, 1.3
    xs = [0.08 + k * (w + g) for k in range(4)]
    y1, y2 = 2.5, 0.6
    row1 = [("Input", ["14 high-mag tomograms", "(11 Å, 0.6 µm)", "1 medium-mag tomogram", "(40 Å, 4.5 µm)"]),
            ("1  Prepare", ["resample high-mag to 40 Å", "project both through", "the specimen slab"]),
            ("2  2D search", ["FFT masked NCC, all", "positions, ±3°; intensity,", "membrane, MIND fused"]),
            ("3  Shared geometry", ["one rotation + scale", "for all 14 tomograms", "1.07°, ×1.035"])]
    row2 = [("Learned check", ["Siamese CNN, trained on", "medium-mag data only;", "finds its own position"]),
            ("4  3D refinement", ["depth sweep, then", "Powell, 7 parameters", "½ patch NCC + ½ NGF"]),
            ("5  Label", ["NCC ≥ 0.2, margin ≥ 4,", "restarts ≤ 4 nm,", "CNN agrees ≤ 16 nm"]),
            ("Output", ["4×4 transform + label", "aligned 3D volumes,", "mosaic, chain to low mag"])]
    for x, (t, l) in zip(xs, row1):
        box(x, y1, w, h, t, l)
    for k, (x, (t, l)) in enumerate(zip(xs, row2)):
        box(x, y2, w, h, t, l, fill="0.92" if k == 0 else "white", dashed=k == 0)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow([(a + w, y1 + h / 2), (b, y1 + h / 2)])
    for a, b in zip(xs[1:-1], xs[2:]):
        arrow([(a + w, y2 + h / 2), (b, y2 + h / 2)])
    mid = (y1 + y2 + h) / 2
    arrow([(xs[3] + w / 2, y1), (xs[3] + w / 2, mid), (xs[1] + w / 2, mid), (xs[1] + w / 2, y2 + h)])
    arrow([(xs[1] + 0.3, y1), (xs[1] + 0.3, mid + 0.12), (xs[0] + w / 2, mid + 0.12), (xs[0] + w / 2, y2 + h)])
    arrow([(xs[0] + w / 2, y2), (xs[0] + w / 2, 0.25), (xs[2] + w / 2, 0.25), (xs[2] + w / 2, y2)])
    save(fig, "fig2_pipeline_slide.png")


# ---------------------------------------------------------------------------------------------------
def fig_architecture(rows, proj, tomo="ts_003"):
    """The pipeline as eight stage boxes, each with what the step sees (real data, one tomogram)
    and the equation it computes. Laid out 16:9 so the same image serves README, summary and deck."""
    from scipy.ndimage import maximum_filter

    from hackathon_alignment.align import coarse_search_2d, downsample, voxel_size_zyx
    from hackathon_alignment.channels import channel_map, fuse, intensity, membrane, mind, project, zscore_map
    from hackathon_alignment.depth_ideas import patch_grid
    from hackathon_alignment.learned import learned_score_map, load_model, prep

    res = json.loads((RES / "results.json").read_text())
    name = next(k for k in res if f"_{tomo}_" in k)
    r = res[name]
    with mrcfile.mmap(MEDIUM, permissive=True) as m:
        med = np.asarray(m.data, dtype=np.float32)
    high_path = HIGH_DIR / f"{name}.mrc"
    with mrcfile.open(high_path, permissive=True) as m:
        high = np.asarray(m.data, dtype=np.float32)
    sc = voxel_size_zyx(str(high_path)) / voxel_size_zyx(MEDIUM) * r["relative_scale"]
    small = downsample(high, sc)
    t2d = project(small)
    L = project(med, (0, SPECIMEN_Z))
    ang = [r["in_plane_angle_deg"]]
    maps = [coarse_search_2d(intensity(L), intensity(t2d), ang)["best_map"],
            coarse_search_2d(membrane(L), membrane(t2d), ang)["best_map"],
            channel_map(mind(L), mind(t2d), ang)["best_map"]]
    S = fuse(maps)
    free = json.loads(Path("results/v5_free_isonet/results.json").read_text())
    scan = json.loads(Path("results/depth_scan_final_isonet/depth_scan.json").read_text())[name]
    summ = {row["name"]: row for row in csv.DictReader(open(RES / "summary.csv"))}
    chk = json.loads(Path("results/learned_check/isonet.json").read_text())[name]
    model = load_model("results/improvements/learned_synthetic/learned_synthetic.pt", device="cpu")
    prior = r["extra"]["prior"]; flip = r["flip"]
    angles = prior["angle"] + np.arange(-3, 3 + 1e-9, 0.5)
    tl = project(downsample(high, sc / r["relative_scale"] * prior["rel_scale"]))[::int(flip[1]), ::int(flip[2])]
    lmap, lrad = learned_score_map(model, prep(L), prep(tl), angles, device="cpu")
    lz = zscore_map(lmap)
    C = next(rr for rr in rows if rr["short"] == tomo)["C"]

    FW, FH = 16.0, 9.6
    fig = plt.figure(figsize=(FW, FH))
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, FW); bg.set_ylim(0, FH); bg.axis("off")

    def ax_at(x, y, w, h):
        a = fig.add_axes([x / FW, y / FH, w / FW, h / FH]); a.set_xticks([]); a.set_yticks([])
        return a

    def plot_at(x, y, w, h):  # leaves room for tick labels
        return fig.add_axes([(x + 0.42) / FW, (y + 0.36) / FH, (w - 0.5) / FW, (h - 0.42) / FH])

    def arrow(pts, lw=1.2):
        for a, b in zip(pts[:-2], pts[1:-1]):
            bg.plot([a[0], b[0]], [a[1], b[1]], color="black", lw=lw)
        bg.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=14, lw=lw, color="black"))

    W, G, H = 3.6, 0.45, 4.25
    xs = [0.15 + k * (W + G) for k in range(4)]
    Y1, Y2 = 5.25, 0.55
    IMG_B, IMG_T = 1.4, H - 0.55  # image band inside a box, from its bottom

    def stage(x, y, title, eqs, fill="white", dashed=False):
        bg.add_patch(Rectangle((x, y), W, H, fc=fill, ec="black", lw=1.2, ls="--" if dashed else "-"))
        bg.text(x + 0.12, y + H - 0.14, title, va="top", fontsize=13.5, weight="bold")
        bg.text(x + 0.12, y + IMG_B - 0.12, eqs, va="top", fontsize=11, linespacing=1.75)

    def crop_box(img, pad=40):
        y0, y1 = int(C[:, 1].min()) - pad, int(C[:, 1].max()) + pad
        x0, x1 = int(C[:, 2].min()) - pad, int(C[:, 2].max()) + pad
        return img[y0:y1, x0:x1], (x0, x1, y1, y0)

    ih = IMG_T - IMG_B  # image band height
    # --- Input ---------------------------------------------------------------------------------
    x, y = xs[0], Y1
    stage(x, y, "Input", "unknown per tomogram: $M_{h\\to m}$, 7 numbers\n"
          "$(\\theta,\\ \\phi_y,\\ \\phi_x,\\ t_x,\\ t_y,\\ t_z,\\ s)$\nrotation, 2 tilts, 3D shift, scale")
    hw = (W - 0.36) / 2
    a = ax_at(x + 0.12, y + IMG_B + 0.25, hw, ih - 0.25)
    a.imshow(flat(proj, 40), cmap="gray")
    y0, y1, x0, x1 = C[:, 1].min(), C[:, 1].max(), C[:, 2].min(), C[:, 2].max()
    a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="r", lw=1.2))
    a.set_xlabel("medium, 40 Å, 4.5 µm", fontsize=9.5)
    a = ax_at(x + 0.24 + hw, y + IMG_B + 0.25, hw, ih - 0.25)
    nz = high.shape[0]
    a.imshow(flat(high[nz // 2 - 5:nz // 2 + 5].mean(0), 40), cmap="gray")
    a.set_xlabel(f"high ×14, 11 Å, 0.6 µm", fontsize=9.5)
    # --- 1 Prepare -----------------------------------------------------------------------------
    x = xs[1]
    stage(x, y, "1  Prepare", "$s = \\frac{11\\,\\mathrm{\\AA}}{40\\,\\mathrm{\\AA}}\\,\\hat s \\approx 0.275\\times 1.035$\n"
          "$I(x,y) = \\sum_{z\\,\\in\\,\\mathrm{slab}} V(x,y,z)$")
    a = ax_at(x + 0.12, y + IMG_B + 0.25, hw, ih - 0.25)
    a.imshow(flat(t2d, 15), cmap="gray"); a.set_xlabel("high, at 40 Å, projected", fontsize=9.5)
    a = ax_at(x + 0.24 + hw, y + IMG_B + 0.25, hw, ih - 0.25)
    a.imshow(flat(crop_box(L)[0], 15), cmap="gray"); a.set_xlabel("medium slab, projected", fontsize=9.5)
    # --- 2 2D search ---------------------------------------------------------------------------
    x = xs[2]
    stage(x, y, "2  2D search (FFT)", "$\\mathrm{NCC}_c(u)$ for every shift $u$ via FFT\n"
          "$S(u) = \\frac{1}{3}\\sum_{c} z\\left(\\mathrm{NCC}_c(u)\\right)$\n"
          "$u^* = \\arg\\max_u S$,  margin $\\Delta = S(u^*) - S_{2\\mathrm{nd}}$")
    mh = (ih - 0.1) / 3
    labs = ["intensity", "membrane", "MIND"]
    ims = [norm(intensity(t2d)), norm(membrane(t2d), (50, 99.5)), norm(mind(t2d)[0])]
    for k in range(3):
        a = ax_at(x + 0.12, y + IMG_T - (k + 1) * mh - k * 0.05 + 0.05, mh, mh)
        a.imshow(ims[k], cmap="gray")
        a.text(0.03, 0.97, labs[k], transform=a.transAxes, va="top", fontsize=8, bbox=dict(fc="white", lw=0, pad=1.5))
    full = np.full(L.shape, np.nan); rad = (S.shape[0] - L.shape[0]) // -2
    full[rad:rad + S.shape[0], rad:rad + S.shape[1]] = S
    iy, ix = np.unravel_index(np.nanargmax(full), full.shape)
    a = ax_at(x + 0.12 + mh + 0.3, y + IMG_B + 0.25, W - mh - 0.54, ih - 0.25)
    v = full[rad:rad + S.shape[0], rad:rad + S.shape[1]]
    a.imshow(maximum_filter(v, 19), cmap="viridis", vmin=np.median(v), vmax=np.nanmax(v))
    ix, iy = ix - rad, iy - rad
    a.plot(ix, iy, "o", ms=14, mfc="none", mec="r", mew=1.5)
    a.set_xlabel(f"fused score $S(u)$: peak {np.nanmax(full):.0f} z", fontsize=9.5)
    bg.annotate("", xy=(x + 0.12 + mh + 0.28, y + IMG_B + ih / 2), xytext=(x + 0.14 + mh, y + IMG_B + ih / 2),
                arrowprops=dict(arrowstyle="-|>", lw=1, color="black"))
    # --- 3 Shared geometry ---------------------------------------------------------------------
    x = xs[3]
    stage(x, y, "3  Shared geometry", "$\\theta_i \\leftarrow \\mathrm{median}_{j\\neq i}\\,\\theta_j = 1.07° \\pm 0.17°$\n"
          "$s_i \\leftarrow \\mathrm{median}_{j\\neq i}\\,s_j = 1.035 \\pm 0.003$\n(one lamella, one microscope)")
    a = plot_at(x + 0.25, y + IMG_B, W - 0.35, ih + 0.05)
    ok = [v for v in free.values() if abs(v["in_plane_angle_deg"]) < 10]
    a.scatter([v["in_plane_angle_deg"] for v in ok], [v["relative_scale"] for v in ok], s=18)
    a.axvline(1.07, color="k", ls="--", lw=0.8); a.axhline(1.035, color="k", ls="--", lw=0.8)
    a.set_xlabel("rotation θ (°), free fit per tomogram", fontsize=9); a.set_ylabel("scale", fontsize=9)
    a.tick_params(labelsize=8)

    # --- Learned check -------------------------------------------------------------------------
    x, y = xs[0], Y2
    stage(x, y, "Learned check (Siamese CNN)",
          "$u_\\mathrm{CNN} = \\arg\\max_u \\sum_c\\, f^{\\,l}_c(I) \\star f^{\\,h}_c(T)$\n"
          "$d_\\mathrm{CNN} = |u_\\mathrm{CNN} - u^*|$\ntrained on medium-mag data only",
          fill="0.93", dashed=True)
    qs = ih - 0.25
    a = ax_at(x + (W - qs) / 2, y + IMG_B + 0.25, qs, qs)
    a.imshow(maximum_filter(lz, 19), cmap="viridis", vmin=np.median(lz), vmax=lz.max())
    py, px = np.array(chk["learned_peak_yx"]) - lrad; qy, qx = np.array(chk["placed_yx"]) - lrad
    a.plot(px, py, "o", ms=14, mfc="none", mec="r", mew=1.5)
    a.plot(qx, qy, "+", ms=10, color="w", mew=1.5)
    a.set_xlabel(f"CNN score map: peak (o) vs placed (+), {chk['dist_vox'] * 4:.0f} nm apart", fontsize=9.5)
    # --- 4 3D refinement -----------------------------------------------------------------------
    x = xs[1]
    stage(x, y, "4  3D refinement",
          "$J = \\frac{1}{2} z(\\mathrm{NCC_{patch}}) + \\frac{1}{2} z(\\mathrm{NGF})$, Powell, 7 params\n"
          "$\\mathrm{NCC_{patch}} = \\sum_k w_k \\mathrm{NCC}_k / \\sum_k w_k$\n"
          "$\\mathrm{NGF} = \\left\\langle \\frac{(\\nabla V \\cdot \\nabla T)^2}{(|\\nabla V|^2+\\epsilon_V^2)(|\\nabla T|^2+\\epsilon_T^2)} \\right\\rangle$")
    pw = (W - 0.36) * 0.55
    a = plot_at(x + 0.2, y + IMG_B, pw, ih + 0.05)
    z = np.array(scan["z"]) * 4
    J = np.array([np.nan if v is None else v for v in scan["hyps"]["final"]["curves"]["j_pad"]], float)
    a.plot(z, J); a.axvline(float(scan["hyps"]["final"]["z_fit"]) * 4, color="r", ls="--", lw=1)
    a.set_xlabel("depth (nm)", fontsize=9); a.set_ylabel("J", fontsize=9); a.tick_params(labelsize=8)
    sl, wts = patch_grid(small)
    qs = W - pw - 0.45
    a = ax_at(x + pw + 0.33, y + IMG_B + 0.25 + (ih - 0.25 - qs) / 2, qs, qs)
    a.imshow(flat(small[small.shape[0] // 2], 15), cmap="gray")
    n = int(round(np.sqrt(len(wts)))); ph, pwd = small.shape[1] / n, small.shape[2] / n
    for k, wk in enumerate(wts):
        a.add_patch(Rectangle(((k % n) * pwd, (k // n) * ph), pwd, ph, fill=False, ec="y", lw=0.7))
    a.set_xlabel("4×4 patches, weights $w_k$", fontsize=9)
    # --- 5 Label -------------------------------------------------------------------------------
    x = xs[2]
    stage(x, y, "5  Label",
          "reliable $\\Leftrightarrow$ NCC $\\geq 0.2$ $\\wedge$ $\\Delta \\geq 4$\n"
          "$\\wedge$ restart spread $\\leq 4$ nm $\\wedge$ $d_\\mathrm{CNN} \\leq 16$ nm\n"
          "2 of 3 pass, or CNN disagrees: uncertain\nfewer: unreliable")
    a = plot_at(x + 0.1, y + IMG_B, W - 0.2, ih + 0.05)
    for k in LABELS:
        pts = [(float(v["candidate_margin"]), float(v["ncc"])) for v in summ.values() if v["reliability"] == k]
        if pts:
            a.scatter(*zip(*pts), color=COLOR[k], s=22, label=f"{k} ({len(pts)})")
    a.axhline(0.2, color="k", ls="--", lw=0.8); a.axvline(4, color="k", ls="--", lw=0.8)
    a.set_xlabel("2D margin Δ", fontsize=9); a.set_ylabel("3D NCC", fontsize=9); a.tick_params(labelsize=8)
    a.legend(fontsize=8, loc="lower right")
    # --- Output --------------------------------------------------------------------------------
    x = xs[3]
    stage(x, y, "Output",
          "$p_m = M_{h\\to m}\\,p_h$  (4×4, per tomogram)\n"
          "aligned volume: $V_h(M^{-1}_{h\\to m}\\,p_m)$\n"
          "$M_{h\\to l} = M_{m\\to l}\\,M_{h\\to m}$")
    img, ext = crop_box(L)
    a = ax_at(x + 0.12, y + IMG_B + 0.25, W - 0.24, ih - 0.25)
    a.imshow(flat(img, 15), cmap="gray", extent=ext, aspect="auto")
    a.add_patch(Polygon(C[[0, 1, 3, 2]][:, [2, 1]], closed=True, fill=False, ec="r", lw=1.5))
    a.set_xlabel(f"{tomo} placed in the medium tomogram", fontsize=9.5)

    # --- arrows --------------------------------------------------------------------------------
    for row_y in (Y1,):
        for a_, b_ in zip(xs[:-1], xs[1:]):
            arrow([(a_ + W, row_y + H / 2), (b_, row_y + H / 2)])
    for a_, b_ in zip(xs[1:-1], xs[2:]):
        arrow([(a_ + W, Y2 + H / 2), (b_, Y2 + H / 2)])
    mid = (Y2 + H + Y1) / 2
    arrow([(xs[3] + W / 2, Y1), (xs[3] + W / 2, mid), (xs[1] + W / 2, mid), (xs[1] + W / 2, Y2 + H)])
    arrow([(xs[1] + 0.5, Y1), (xs[1] + 0.5, mid + 0.1), (xs[0] + W / 2, mid + 0.1), (xs[0] + W / 2, Y2 + H)])
    arrow([(xs[0] + W / 2, Y2), (xs[0] + W / 2, 0.22), (xs[2] + W / 2, 0.22), (xs[2] + W / 2, Y2)])
    bg.text(xs[2] + W / 2 + 0.1, mid + 0.03, "$\\theta, s$ fixed;  start at $u^*$", fontsize=10, va="bottom")
    bg.text(xs[1] + W / 2 + 0.1, 0.25, "$d_\\mathrm{CNN}$", fontsize=10, va="bottom")
    from matplotlib.transforms import Bbox
    for nm, bb in [("fig2_architecture_2d.png", Bbox([[0.05, Y1 - 0.015], [FW - 0.05, Y1 + H + 0.08]])),
                   ("fig2_architecture_3d.png", Bbox([[0.05, 0.12], [FW - 0.05, Y2 + H + 0.015]]))]:
        fig.savefig(OUT / nm, dpi=DPI, bbox_inches=bb); print("wrote", OUT / nm)
    save(fig, "fig2_architecture.png")


# ---------------------------------------------------------------------------------------------------
def fig_footprints(rows, proj):
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.imshow(flat(proj, 40), cmap="gray")
    for r in rows:
        P = r["C"][[0, 1, 3, 2]][:, [2, 1]]
        ax.add_patch(Polygon(P, closed=True, fill=False, ec=COLOR[r["label"]], lw=1.8))
        c = P.mean(0)
        ax.text(c[0], c[1], r["short"][3:], color="white", ha="center", va="center", fontsize=9,
                bbox=dict(fc="black", alpha=0.5, lw=0, pad=1))
    ax.legend(handles=[Patch(fill=False, ec=COLOR[k], lw=1.8, label=f"{k} ({sum(r['label'] == k for r in rows)})") for k in LABELS],
              loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_xlabel("x (medium voxels, 4 nm)"); ax.set_ylabel("y (medium voxels, 4 nm)")
    ax.set_title("Placements on the medium tomogram")
    save(fig, "fig3_footprints.png")


# ---------------------------------------------------------------------------------------------------
def draw3d(ax, rows, proj, elev=28, azim=-60, labels=True):
    um = 0.004
    step = 8
    floor = norm((gaussian_filter(proj, 3) - gaussian_filter(proj, 40))[::step, ::step])
    ny, nx = floor.shape
    X, Y = np.meshgrid(np.arange(nx + 1) * step * um, np.arange(ny + 1) * step * um)
    z0 = min(0, min(r["C"][:, 0].min() for r in rows)) * um
    ax.plot_surface(X, Y, np.zeros_like(X) + z0, facecolors=plt.cm.gray(floor), rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False, zorder=0)
    slab = np.array([[x, y, z] for z in (0, SPECIMEN_Z) for y in (0, MED_SHAPE[1]) for x in (0, MED_SHAPE[2])]) * um
    ax.add_collection3d(Line3DCollection([[slab[a], slab[b]] for a, b in EDGES], colors="0.5", lw=0.6, zorder=1))
    for r in rows:
        P = r["C"][:, ::-1] * um
        c = COLOR[r["label"]]
        ax.add_collection3d(Poly3DCollection([[P[k] for k in f] for f in FACES], facecolor=c, alpha=0.5,
                                             edgecolor=c, lw=0.8, zorder=5))
        if labels:
            top = P[[4, 5, 6, 7]].mean(0)
            ax.text(top[0], top[1], P[:, 2].max() + 0.01, r["short"][3:], fontsize=7, ha="center", zorder=20)
    ax.set_xlim(0, MED_SHAPE[2] * um); ax.set_ylim(0, MED_SHAPE[1] * um); ax.set_zlim(z0, SPECIMEN_Z * um)
    ax.set_box_aspect((1, 1, 0.3))
    ax.view_init(elev=elev, azim=azim)
    ax.set_zticks([0, 0.1, 0.2])
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)"); ax.set_zlabel("z (µm)")


def fig_3d(rows, proj):
    fig = plt.figure(figsize=(13, 5.2))
    ax = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    draw3d(ax, rows, proj)
    ax.set_title("(a) Placements in 3D (z stretched ×3)")
    bx = fig.add_subplot(1, 2, 2)
    order = sorted(rows, key=lambda r: r["short"])
    for i, r in enumerate(order):
        lo, hi = r["C"][:, 0].min() * 4, r["C"][:, 0].max() * 4
        bx.barh(i, hi - lo, left=lo, color=COLOR[r["label"]])
    bx.axvline(0, color="k", lw=0.8, ls="--"); bx.axvline(SPECIMEN_Z * 4, color="k", lw=0.8, ls="--")
    bx.set_yticks(range(len(order)), [r["short"] for r in order]); bx.invert_yaxis()
    bx.set_xlabel("depth in the medium tomogram (nm)")
    bx.set_title("(b) Depth range of each tomogram (dashed: specimen slab)")
    bx.legend(handles=[Patch(color=COLOR[k], label=k) for k in LABELS], loc="lower right")
    fig.tight_layout()
    save(fig, "fig4_3d.png")


def video_3d(rows, proj, n=144, fps=24):
    sys.path.insert(0, str(Path(__file__).parent))
    import make_3d_animation as anim
    anim.OUT = OUT
    fig = plt.figure(figsize=(9.6, 5.6), dpi=110)
    frames = []
    for i in range(n):
        fig.clf()
        ax = fig.add_axes([-0.05, -0.08, 1.1, 1.12], projection="3d", computed_zorder=False)
        t = i / n
        draw3d(ax, rows, proj, elev=26 + 12 * np.sin(2 * np.pi * t), azim=-60 + 360 * t)
        ax.set_axis_off()
        fig.legend(handles=[Patch(color=COLOR[k], label=k) for k in LABELS], loc="lower left")
        frames.append(anim.frame_of(fig))
    plt.close(fig)
    anim.write(frames, "rotate3d", fps)


def video_depth(rows, tomo="ts_003", fps=12, s=2.4, pad=70):
    """Sweep down through one placement: the medium tomogram with the high-mag tomogram pasted in by the
    fitted 3D transform, slice by slice, and a gauge of where the slice is in the specimen."""
    sys.path.insert(0, str(Path(__file__).parent))
    import make_3d_animation as anim
    from scipy.ndimage import binary_dilation, map_coordinates
    anim.OUT = OUT
    r = next(r for r in rows if r["short"] == tomo)
    M = np.asarray(json.loads((RES / "results.json").read_text())[r["name"]]["matrix"])
    Minv = np.linalg.inv(M)
    C = r["C"]
    y0, y1 = int(C[:, 1].min()) - pad, int(np.ceil(C[:, 1].max())) + pad
    x0, x1 = int(C[:, 2].min()) - pad, int(np.ceil(C[:, 2].max())) + pad
    zlo, zhi = C[:, 0].min(), C[:, 0].max()
    with mrcfile.mmap(MEDIUM, permissive=True) as m:
        med = np.asarray(m.data[:SPECIMEN_Z + 2, y0:y1, x0:x1], dtype=np.float32)
    with mrcfile.open(HIGH_DIR / f"{r['name']}.mrc", permissive=True) as m:
        high = gaussian_filter(np.asarray(m.data, dtype=np.float32), 1.2)
    mr, hr = np.percentile(med[:SPECIMEN_Z], [1, 99]), np.percentile(high, [1, 99])
    sc = lambda a, rg: np.clip((a - rg[0]) / (rg[1] - rg[0]), 0, 1)
    H, W = int((y1 - y0) * s), int((x1 - x0) * s)
    yy, xx = np.mgrid[:H, :W]
    my, mx = y0 + yy / s, x0 + xx / s
    zs = np.arange(max(zlo, 0) - 4, zhi + 4, 0.5)
    zs = np.concatenate([zs, zs[::-1]])
    fig = plt.figure(figsize=(9.6, 5.6), dpi=110)
    frames = []
    for z in zs:
        img = sc(map_coordinates(med, [np.full(yy.shape, z), yy / s, xx / s], order=1, mode="nearest"), mr)
        p = (Minv @ np.stack([np.full(yy.shape, z), my, mx, np.ones(yy.shape)]).reshape(4, -1))[:3].reshape(3, H, W)
        inside = np.all([(p[k] >= 0) & (p[k] <= HIGH_SHAPE[k] - 1) for k in range(3)], axis=0)
        if inside.any():
            img = np.where(inside, sc(map_coordinates(high, p, order=1, mode="nearest"), hr), img)
        rgb = np.dstack([img] * 3)
        rgb[binary_dilation(inside, iterations=3) & ~inside] = (1, 0, 0)
        fig.clf()
        ax = fig.add_axes([0.02, 0.04, 0.6, 0.84]); ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([])
        state = "high-mag tomogram pasted in (red outline)" if inside.any() else "outside the high-mag tomogram"
        ax.set_title(f"{tomo}, depth {z * 4:.0f} nm: {state}", fontsize=10)
        g = fig.add_axes([0.72, 0.22, 0.22, 0.66])
        g.axhspan(0, SPECIMEN_Z * 4, color="0.9", label="medium specimen")
        g.axhspan(zlo * 4, zhi * 4, xmin=0.25, xmax=0.75, fc="none", ec="r", lw=1.5, label="high-mag box")
        g.axhline(z * 4, color="k", lw=2, label="current slice")
        g.set_ylim(SPECIMEN_Z * 4 + 10, min(zlo * 4, 0) - 10)
        g.set_xticks([]); g.set_ylabel("depth (nm)")
        g.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8)
        frames.append(anim.frame_of(fig))
    plt.close(fig)
    anim.write(frames, "depth_sweep", fps)


# ---------------------------------------------------------------------------------------------------
def fig_ortho(tomo="ts_003"):
    name = next(p.stem for p in (RES / "aligned" / "low_in_high_frame").glob(f"*{tomo}*.mrc"))
    with mrcfile.open(HIGH_DIR / f"{name}.mrc", permissive=True) as m:
        high = norm(gaussian_filter(np.asarray(m.data, dtype=np.float32), 2.0))
    with mrcfile.open(RES / "aligned" / "low_in_high_frame" / f"{name}.mrc", permissive=True) as m:
        med = norm(np.asarray(m.data, dtype=np.float32))
    nz, ny, nx = high.shape
    yy, xx = np.mgrid[:ny, :nx]
    cb = np.broadcast_to(((yy // 92 + xx // 92) % 2).astype(bool), high.shape) ^ ((np.arange(nz)[:, None, None] // 34) % 2).astype(bool)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.8))
    for a, v, t in zip(ax, [high, med, np.where(cb, high, med)],
                       ["(a) High-mag tomogram", "(b) Medium tomogram, resampled", "(c) Checkerboard of (a) and (b)"]):
        a.imshow(ortho(v), cmap="gray", vmin=0, vmax=1)
        a.set_title(t); a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{tomo}: x–y cut (top left), x–z cut (bottom), y–z cut (right)")
    fig.tight_layout()
    save(fig, "fig5_orthoslices.png")


# ---------------------------------------------------------------------------------------------------
def fig_method(rows, tomo="ts_003", which=("2d", "3d"), out="fig2b_method.png", figsize=(17, 10.5)):
    """Method in eight panels: the data each step works on, and its equation."""
    from hackathon_alignment.align import coarse_search_2d, downsample, voxel_size_zyx
    from hackathon_alignment.channels import channel_map, fuse, intensity, membrane, mind, project
    from hackathon_alignment.depth_ideas import patch_grid

    res = json.loads((RES / "results.json").read_text())
    name = next(k for k in res if f"_{tomo}_" in k)
    r = res[name]
    with mrcfile.mmap(MEDIUM, permissive=True) as m:
        med = np.asarray(m.data, dtype=np.float32)
    high_path = HIGH_DIR / f"{name}.mrc"
    with mrcfile.open(high_path, permissive=True) as m:
        high = np.asarray(m.data, dtype=np.float32)
    sc = voxel_size_zyx(str(high_path)) / voxel_size_zyx(MEDIUM) * r["relative_scale"]
    small = downsample(high, sc)
    t2d = project(small)
    L = project(med, (0, SPECIMEN_Z))
    ang = [r["in_plane_angle_deg"]]
    maps = [coarse_search_2d(intensity(L), intensity(t2d), ang)["best_map"],
            coarse_search_2d(membrane(L), membrane(t2d), ang)["best_map"],
            channel_map(mind(L), mind(t2d), ang)["best_map"]]
    S = fuse(maps)
    free = json.loads(Path("results/v5_free_isonet/results.json").read_text())
    scan = json.loads(Path("results/depth_scan_final_isonet/depth_scan.json").read_text())[name]
    summ = {row["name"]: row for row in csv.DictReader(open(RES / "summary.csv"))}

    fig = plt.figure(figsize=figsize)
    both = len(which) == 2
    if both:
        gs = fig.add_gridspec(4, 4, height_ratios=[1, 0.5, 1, 0.5], hspace=0.3, wspace=0.45, top=0.93, bottom=0.02, left=0.04, right=0.98)
    else:
        gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.42], hspace=0.22, wspace=0.45, top=0.93, bottom=0.0, left=0.05, right=0.98)
    R2 = 0
    R3 = 2 if both else 0

    def eq(col, row, text):
        a = fig.add_subplot(gs[row, col]); a.axis("off")
        a.text(0.0, 0.95, text, va="top", fontsize=10.5, linespacing=1.8, transform=a.transAxes)

    if "2d" in which:
        # (a) prepare
        a = fig.add_subplot(gs[R2, 0])
        a.imshow(flat(t2d, 15), cmap="gray"); a.set_xticks([]); a.set_yticks([])
        a.set_title("(a) Prepare: resample and project")
        eq(0, R2+1, r"$s = \frac{11\,\mathrm{\AA}}{40\,\mathrm{\AA}}\cdot\hat{s} \approx 0.275 \times 1.035$" "\n"
                 r"$I(x,y) = \sum_{z \in \mathrm{slab}} V(x,y,z)$")
        # (b) evidence maps
        a = fig.add_subplot(gs[R2, 1])
        h = t2d.shape[0]
        strip = np.hstack([norm(intensity(t2d)), np.ones((h, 6)), norm(membrane(t2d), (50, 99.5)), np.ones((h, 6)), norm(mind(t2d)[0])])
        a.imshow(strip, cmap="gray"); a.set_xticks([(h + 6) * k + h / 2 for k in range(3)], ["intensity", "membrane", "MIND"]); a.set_yticks([])
        a.set_title("(b) Three evidence maps")
        eq(1, R2+1, r"membrane: Sato ridge filter, $\sigma \in \{1, 1.5, 2\}$" "\n"
                 r"MIND: $\exp(-D(p,r)\,/\,V(p))$, 4 offsets $r$")
        # (c) FFT search
        a = fig.add_subplot(gs[R2, 2])
        full = np.full(L.shape, np.nan); rad = (S.shape[0] - L.shape[0]) // -2
        full[rad:rad + S.shape[0], rad:rad + S.shape[1]] = S
        iy, ix = np.unravel_index(np.nanargmax(full), full.shape)
        from scipy.ndimage import maximum_filter
        sm = maximum_filter(np.nan_to_num(full, nan=0.0), 25)  # widen peaks so they survive display scaling
        im = a.imshow(sm, cmap="viridis", vmin=0, vmax=np.nanmax(full)); a.plot(ix, iy, "o", ms=16, mfc="none", mec="r", mew=1.5)
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.02)
        a.set_xticks([]); a.set_yticks([]); a.set_title("(c) Fused score S(u) (peaks widened)")
        eq(2, R2+1, r"$\mathrm{NCC}_c(u) = \frac{\langle (I_c - \bar I_c)(T_c - \bar T_c) \rangle_{m,u}}{\sigma_{I_c}\,\sigma_{T_c}}$, all $u$ via FFT" "\n"
                 r"$S(u) = \frac{1}{3}\sum_c z(\mathrm{NCC}_c(u))$" "\n"
                 r"margin $\Delta = S_\mathrm{best} - S_\mathrm{runner\,up}$")
        # (d) shared geometry
        a = fig.add_subplot(gs[R2, 3])
        ok = [v for v in free.values() if abs(v["in_plane_angle_deg"]) < 10]
        th = [v["in_plane_angle_deg"] for v in ok]; scl = [v["relative_scale"] for v in ok]
        a.scatter(th, scl, label="free fits (|θ| < 10°)")
        a.axvline(1.07, color="k", ls="--", lw=0.8); a.axhline(1.035, color="k", ls="--", lw=0.8)
        a.set_xlabel("in-plane rotation (°)"); a.set_ylabel("scale"); a.set_title("(d) Shared geometry"); a.legend()
        eq(3, R2+1, r"$\theta_i \leftarrow \mathrm{median}_{j \neq i}\,\theta_j = 1.07° \pm 0.17°$" "\n"
                 r"$s_i \leftarrow \mathrm{median}_{j \neq i}\,s_j = 1.035 \pm 0.003$")

    if "3d" in which:
        # (e) depth sweep
        a = fig.add_subplot(gs[R3, 0])
        z = np.array(scan["z"]) * 4; J = np.array([np.nan if v is None else v for v in scan["hyps"]["final"]["curves"]["j_pad"]], float)
        a.plot(z, J); a.axvline(float(scan["hyps"]["final"]["z_fit"]) * 4, color="r", ls="--", lw=1, label="fitted depth")
        a.set_xlabel("depth of box top (nm)"); a.set_ylabel("J"); a.set_title("(e) Depth sweep"); a.legend()
        eq(0, R3+1, r"$J = \frac{1}{2}\,z(\mathrm{NCC_{patch}}) + \frac{1}{2}\,z(\mathrm{NGF})$" "\n"
                 r"$z(\cdot)$: vs 16 wrong poses; overhang $\times\frac{1}{2}$" "\n"
                 r"Powell over $(\theta, \phi_y, \phi_x, t_x, t_y, t_z, s)$")
        # (f) patch NCC weights
        a = fig.add_subplot(gs[R3, 1])
        sl, w = patch_grid(small)
        a.imshow(flat(small[small.shape[0] // 2], 15), cmap="gray")
        n = int(round(np.sqrt(len(w)))); ph, pw = small.shape[1] / n, small.shape[2] / n
        for k, wk in enumerate(w):
            y0, x0 = (k // n) * ph, (k % n) * pw
            a.add_patch(Rectangle((x0, y0), pw, ph, fill=False, ec="y", lw=0.8))
            a.text(x0 + pw / 2, y0 + ph / 2, f"{wk:.2f}", color="w", ha="center", va="center", fontsize=8, bbox=dict(fc="k", alpha=0.5, lw=0, pad=1))
        a.set_xticks([]); a.set_yticks([]); a.set_title("(f) Patch weights $w_k$ (4 × 4)")
        eq(1, R3+1, r"$\mathrm{NCC_{patch}} = \sum_k w_k\,\mathrm{NCC}_k \,/ \sum_k w_k$" "\n"
                 r"$w_k = \min(\mathrm{Var}(T_k),\ 2\,\mathrm{median})$" "\n"
                 r"$\mathrm{NGF} = \left\langle \frac{(\nabla V\cdot\nabla T)^2}{(|\nabla V|^2+\epsilon_V^2)(|\nabla T|^2+\epsilon_T^2)} \right\rangle$")
        # (g) label
        a = fig.add_subplot(gs[R3, 2])
        for k in LABELS:
            pts = [(float(v["candidate_margin"]), float(v["ncc"])) for v in summ.values() if v["reliability"] == k]
            if pts:
                a.scatter(*zip(*pts), color=COLOR[k], label=k)
        a.axhline(0.2, color="k", ls="--", lw=0.8); a.axvline(4, color="k", ls="--", lw=0.8)
        a.set_xlabel("margin Δ"); a.set_ylabel("3D NCC"); a.set_title("(g) Reliability label"); a.legend(loc="lower right")
        eq(2, R3+1, r"reliable $\Leftrightarrow$ NCC $\geq 0.2$ $\wedge$ $\Delta \geq 4$" "\n"
                 r"$\wedge$ restart spread $\leq 4$ nm" "\n"
                 r"$\wedge$ $d_\mathrm{CNN} \leq 16$ nm (Siamese CNN)")
        # (h) output
        a = fig.add_subplot(gs[R3, 3])
        C = next(rr for rr in rows if rr["short"] == tomo)["C"]
        pad = 40
        y0, y1 = int(C[:, 1].min()) - pad, int(C[:, 1].max()) + pad
        x0, x1 = int(C[:, 2].min()) - pad, int(C[:, 2].max()) + pad
        a.imshow(flat(L[y0:y1, x0:x1], 15), cmap="gray", extent=(x0, x1, y1, y0))
        P = C[[0, 1, 3, 2]][:, [2, 1]]
        a.add_patch(Polygon(P, closed=True, fill=False, ec="r", lw=1.5))
        a.set_xticks([]); a.set_yticks([]); a.set_title(f"(h) Output: placed box ({tomo})")
        eq(3, R3+1, r"$p_m = M_{h \to m}\,p_h$ (4 × 4, zyx)" "\n"
                 r"resample: $V_h(M^{-1} p_m)$ into the medium grid" "\n"
                 r"$M_{h \to l} = M_{m \to l}\,M_{h \to m}$")

    if both:
        fig.text(0.01, 0.985, "2D: where on the medium image", fontsize=13, weight="bold", va="top")
        y3 = fig.axes[-2].get_position().y1
        fig.text(0.01, y3 + 0.045, "3D: depth, tilt and scale, then the label", fontsize=13, weight="bold", va="bottom")
    save(fig, out)


def fig_aligned2d(tomo="ts_011"):
    """Aligned 2D images: the medium image, the high-mag tomogram resampled into it, and the mosaic."""
    t = json.loads((RES / "aligned" / "transforms.json").read_text())["tomograms"]
    name = next(k for k in t if f"_{tomo}_" in k)
    e = t[name]
    (z0, y0, x0), (dz, dy, dx) = e["footprint_start_low_zyx"], e["footprint_shape_low_zyx"]
    pad = 40
    with mrcfile.mmap(MEDIUM, permissive=True) as m:
        med = np.asarray(m.data[max(z0, 0):z0 + dz, y0 - pad:y0 + dy + pad, x0 - pad:x0 + dx + pad], np.float32).mean(0)
    with mrcfile.mmap(RES / "aligned" / "mosaic_low_frame.mrc", permissive=True) as m:
        mos = np.asarray(m.data[max(z0, 0):z0 + dz, y0 - pad:y0 + dy + pad, x0 - pad:x0 + dx + pad], np.float32).mean(0)
    with mrcfile.mmap(RES / "aligned" / "high_in_low_frame" / f"{name}.mrc", permissive=True) as m:
        hi = np.asarray(m.data, np.float32)
    hi2 = np.where(hi == 0, np.nan, hi).astype(np.float32)
    hip = np.nanmean(hi2, 0)
    canvas = np.full(med.shape, np.nan, np.float32)
    canvas[pad:pad + hip.shape[0], pad:pad + hip.shape[1]] = hip
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
    ax[0].imshow(flat(med, 15), cmap="gray"); ax[0].set_title(f"(a) Medium tomogram ({tomo} region)")
    good = np.isfinite(canvas)
    show = np.full(canvas.shape, np.nan); show[good] = norm(canvas[good])
    ax[1].imshow(show, cmap="gray"); ax[1].set_title("(b) High-mag tomogram, resampled into (a)")
    ax[2].imshow(flat(mos, 15), cmap="gray"); ax[2].contour(good, [0.5], colors="r", linewidths=1)
    ax[2].set_title("(c) Mosaic: (b) pasted into (a)")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    save(fig, "fig8_aligned2d.png")


# ---------------------------------------------------------------------------------------------------
def fig_benchmark():
    std = [r for r in csv.DictReader(open("results/benchmark/benchmark_summary.csv")) if r["kind"] == "synthetic"]
    hard = list(csv.DictReader(open("results/hard_bench_final/benchmark_summary.csv")))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for a, rows, title in [(ax[0], std, "(a) Known-answer benchmark (24)"), (ax[1], hard, "(b) Harder benchmark: warping, dose blur (24)")]:
        for k in LABELS:
            pts = [(i, float(r["true_error_nm"])) for i, r in enumerate(rows) if r["reliability"] == k]
            if pts:
                a.scatter(*zip(*pts), color=COLOR[k], label=f"{k} ({len(pts)})")
        a.axhline(4, color="k", ls="--", lw=0.8)
        a.set_yscale("log"); a.set_xlabel("synthetic tomogram"); a.set_title(title); a.legend()
    ax[0].set_ylabel("true error, worst corner (nm)")
    ax[0].text(0, 4.4, "1 medium voxel (4 nm)", fontsize=9)
    fig.tight_layout()
    save(fig, "fig6_benchmark.png")


def fig_crossrec():
    def load_set(s):
        d = json.loads(Path(f"results/joint_final_{s}/results.json").read_text())
        return {"ts_" + k.split("_ts_")[1][:3]: v for k, v in d.items()}
    iso, raw, dec = load_set("isonet"), load_set("raw"), load_set("deconv")
    names = sorted(iso)
    d_raw = [corner_distance(np.array(raw[n]["matrix"]), np.array(iso[n]["matrix"]), HIGH_SHAPE) * 4 for n in names]
    d_dec = [corner_distance(np.array(dec[n]["matrix"]), np.array(iso[n]["matrix"]), HIGH_SHAPE) * 4 for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(x, d_raw, label="raw vs IsoNet")
    ax.scatter(x, d_dec, marker="s", label="deconvolved vs IsoNet")
    ax.axhline(4, color="k", ls="--", lw=0.8)
    ax.set_xticks(x, [f"{n[3:]}\n{iso[n]['reliability']}" for n in names], fontsize=8)
    ax.set_yscale("log"); ax.set_ylabel("placement change, worst corner (nm)")
    ax.set_title("Same pipeline on independently processed reconstructions")
    ax.legend()
    fig.tight_layout()
    save(fig, "fig7_crossrec.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    plt.rcdefaults()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load(RES)
    proj = medium_projection()
    fig_data(rows, proj)
    fig_pipeline()
    fig_pipeline_slide()
    fig_architecture(rows, proj)
    fig_footprints(rows, proj)
    fig_3d(rows, proj)
    fig_ortho()
    fig_benchmark()
    fig_crossrec()
    fig_method(rows)
    fig_method(rows, which=("2d",), out="fig2c_method_2d.png", figsize=(13.5, 5.2))
    fig_method(rows, which=("3d",), out="fig2d_method_3d.png", figsize=(13.5, 5.2))
    fig_aligned2d()
    if not a.no_video:
        video_3d(rows, proj)
        video_depth(rows)


if __name__ == "__main__":
    main()

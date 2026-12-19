"""Annotated concept figures for the key-documentation (poster) document: docs/figures/poster_*.png.

Most panels are drawn from real results in results/; the transform and overlap sketches are schematic.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from scipy.ndimage import gaussian_filter, map_coordinates

INK, INK2, GRID = "#0b0b0b", "#5c5c5c", "#e7e7e7"
ORANGE, BLUE = "#f47230", "#257de0"
STATUS = {"reliable": ("#0aac23", "-", "o"), "uncertain": ("#fbb315", "--", "s"), "unreliable": ("#dc3c3d", ":", "X")}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "cm"})
OUT = Path("docs/figures")
HIGH_SHAPE = (68, 552, 552)


def ts(k: str) -> str:
    return re.search(r"ts_(\d+)", k).group(1)


def load(folder):
    return {ts(k): v for k, v in json.loads((Path(folder) / "results.json").read_text()).items()}


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def flat(img, s=25):
    img = img - gaussian_filter(img, s)
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / (hi - lo), 0, 1)


def box(ax, x, y, w, h, title, lines=(), fc="#f2f4f6", ec="#c2c2c2", fs=11, step=0.29, top=0.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.3))
    ax.text(x + 0.12, y + h - 0.15, title, ha="left", va="top", fontsize=fs, fontweight="bold", color=INK)
    for i, ln in enumerate(lines):
        ax.text(x + 0.12, y + h - top - i * step, ln, ha="left", va="top", fontsize=fs - 2.2, color=INK2)


def arrow(ax, a, b, color="#9aa3ab", rad=0.0, lw=1.8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"))


# ------------------------------------------------------------------ 1. end-to-end workflow
def workflow():
    fig, ax = plt.subplots(figsize=(15, 8.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    W, H = 3.25, 1.75
    row1 = [
        ("1  Get the data", ["fetch_zenodo.py", "stream .tar.zst, stop early", "7.3 GB read of 72 GB", "44 tomograms, ~28 min"], "#f2f4f6"),
        ("2  Free fit", ["run_alignment.py", "every angle 0–360°, 2° steps", "2D FFT search → 3D refine", "14 tomograms, ~2 h CPU"], "#f2f4f6"),
        ("3  Shared geometry", ["shared_parameters()", "median of 7 confident fits", "leave-one-out per tomogram", "θ = 1.07°,  ρ = 1.035"], "#dbe9fa"),
        ("4  Joint fit (fused)", ["run_joint_fit.py --evidence fused", "int + membrane + MIND, slab z 0–50", "3D: z(NCC) + z(NGF), ±3 vox", "~4 min per tomogram"], "#fde3d6"),
    ]
    row2 = [
        ("8  Report", ["make_final_figure.py", "summary figure, overlays", "README, write-up, slides"], "#f2f4f6"),
        ("7  Export", ["export_aligned.py", "matrices (voxel, Å), MRC volumes", "mosaic + label volume, 2.2 GB"], "#f2f4f6"),
        ("6  Medium → low", ["run_alignment.py (free)", "NCC 0.54, spread 0.3 nm", "M(h→l) = M(m→l) · M(h→m)"], "#f2f4f6"),
        ("5  Check & label", ["re-run on raw + deconvolved", "NCC · margin · stability", "9 reliable / 4 uncertain / 1 unreliable"], "#e2f5e5"),
    ]
    xs = [0.3 + i * (W + 0.45) for i in range(4)]
    for (t, ln, fc), x in zip(row1, xs):
        box(ax, x, 5.6, W, H, t, ln, fc=fc)
    for (t, ln, fc), x in zip(row2, xs):
        box(ax, x, 3.0, W, H - 0.25, t, ln, fc=fc)
    for i in range(3):
        arrow(ax, (xs[i] + W, 6.45), (xs[i + 1], 6.45))
        arrow(ax, (xs[i + 1], 3.75), (xs[i] + W, 3.75))
    arrow(ax, (xs[3] + W / 2, 5.6), (xs[3] + W / 2, 4.5), rad=0.0)
    # side studies (feed the choice of evidence in step 4)
    bw = 3.4
    side = [("Side study: evidence ablation", ["ablation_2d.py — margin per channel", "intensity 8.7 → slab 12.0", "membrane 15.4 → fused 17.8"], "#fff7ec", ORANGE),
            ("Side study: learned channel", ["learned_channel.py — Siamese CNN", "Kaggle GPU 63 min; margin 6.6", "no gain when fused → not used"], "#fff7ec", ORANGE),
            ("Adopted: MIND + NGF", ["MIND: same placements, +0.5 z", "NGF: reconstructions agree", "reliable worst 6.9 → 3.8 nm"], "#e2f5e5", "#0aac23"),
            ("Compute", ["GitHub Actions + Kaggle (CPU)", "Kaggle GPU only for the CNN", "laptop: figures, tests (12 pass)"], "#f2f4f6", "#c2c2c2")]
    for i, (t, ln, fc, ec) in enumerate(side):
        box(ax, 0.3 + i * (bw + 0.27), 0.35, bw, 1.75, t, ln, fc=fc, ec=ec, fs=10.5)
    ax.text(0.3, 2.35, "Side studies — they decided which evidence step 4 uses", fontsize=11, color=ORANGE, fontweight="bold")
    ax.text(0.3, 8.05, "End-to-end workflow", fontsize=15, fontweight="bold", color=INK, va="top")
    ax.text(5.0, 8.05, "each box: script · what it does · key number", fontsize=11, color=INK2, va="top")
    save(fig, "poster_workflow.png")


# ------------------------------------------------------------------ 2. transform model + corner distance
def transform():
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axs[0]
    ax.set_xlim(-60, 1180)
    ax.set_ylim(1180, -90)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1122, 1122, fc="#f3f3f3", ec="#9aa3ab", lw=1.5))
    ax.text(1122 / 2, 1160, "medium-mag frame: 1122 × 1122 voxels, 40 Å (4.5 µm)", ha="center", va="top", color=INK2)
    th = np.deg2rad(12)  # exaggerated for visibility (real: 1.07°)
    side = 552 * 0.275 * 1.035 * 1.6
    c = np.array([760.0, 330.0])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    sq = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * side / 2
    pts = (R @ sq.T).T + c
    ax.add_patch(Polygon(pts[:, ::-1], closed=True, fc="#fde3d6", ec=ORANGE, lw=2.5))
    ax.text(c[1], c[0], "high-mag\ntomogram", ha="center", va="center", fontsize=11, color=INK)
    arrow(ax, (0, 0), (pts[0, 1], pts[0, 0]), color=BLUE, lw=2)
    ax.text(pts[0, 1] / 2 - 40, pts[0, 0] / 2 + 20, r"$\mathbf{t}$", fontsize=18, color=BLUE)
    ax.annotate("", xy=(c[1] + 150 * np.cos(th), c[0] + 150 * np.sin(th)), xytext=(c[1] + 150, c[0]),
                arrowprops=dict(arrowstyle="-|>", color=INK, connectionstyle="arc3,rad=0.25"))
    ax.plot([c[1], c[1] + 170], [c[0], c[0]], color=INK2, lw=1, ls=":")
    ax.text(c[1] + 175, c[0] + 45, r"$\theta$", fontsize=16)
    ax.text(c[1] - side / 2 - 10, c[0] + side / 2 + 60, r"side $= 552\,s_0\,\rho \approx 157$ voxels", fontsize=11, color=INK2)
    ax.text(-40, -50, r"$\mathbf{x}_l = A\,\mathbf{x}_h + \mathbf{t},\qquad A = s_0\,\rho\,R_z(\theta)\,R_y(\varphi_y)\,R_x(\varphi_x)\,F$",
            fontsize=15, color=INK)
    ax.text(500, 170, r"$s_0 = v_h / v_l = 11\,\mathrm{\AA} / 40\,\mathrm{\AA} = 0.275$", fontsize=14)
    ax.text(500, 300, r"$\rho = e^{\kappa/100} \approx 1.035$", fontsize=14, color=INK2)
    ax.text(500, 370, "(fitted scale correction)", fontsize=13, color=INK2)
    ax.text(500, 450, r"$F$ = axis flips (none needed here)", fontsize=12, color=INK2)
    ax.text(560, 1050, "rotation drawn 12° for visibility (real: 1.07°)", fontsize=9.5, color=INK2, style="italic")
    # corner distance
    ax = axs[1]
    ax.set_xlim(-1.4, 1.6)
    ax.set_ylim(-1.45, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    sq = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1], [-1, -1]], float)
    a = 0.12
    R2 = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    sq2 = (R2 @ sq.T).T * 1.04 + np.array([0.12, 0.08])
    ax.plot(sq[:, 0], sq[:, 1], color=BLUE, lw=2.5, label=r"$M_1$")
    ax.plot(sq2[:, 0], sq2[:, 1], color=ORANGE, lw=2.5, ls="--", label=r"$M_2$")
    dists = np.linalg.norm(sq2[:4] - sq[:4], axis=1)
    k = int(np.argmax(dists))
    for j in range(4):
        ax.plot([sq[j, 0], sq2[j, 0]], [sq[j, 1], sq2[j, 1]], color=INK if j == k else "#9aa3ab", lw=2.2 if j == k else 1)
    ax.text(sq2[k, 0] + 0.05, sq2[k, 1] + 0.08, "worst corner", fontsize=11)
    ax.text(-1.35, 1.55, "Corner distance: one number for pose error", fontsize=12.5, fontweight="bold", va="top")
    ax.text(-0.95, 0.85, r"$M_1$", fontsize=15, color=BLUE)
    ax.text(0.85, 1.25, r"$M_2$", fontsize=15, color=ORANGE)
    ax.text(-1.35, -1.25, r"$d(M_1,M_2)=\max_{k=1..8}\;\|M_1\mathbf{c}_k-M_2\mathbf{c}_k\|$", fontsize=15)
    ax.text(-1.35, -1.45, "combines shift, rotation and scale error into one length", fontsize=10, color=INK2)
    save(fig, "poster_transform.png")


# ------------------------------------------------------------------ 3. slab projection (real side view)
def slab(med):
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axs[0]
    xz = med[:, 500:620, :].mean(axis=1)  # z × x, averaged over a y band
    ax.imshow(flat(xz, 15), cmap="gray", aspect=2.2)
    ax.axhspan(-0.5, 50, color=ORANGE, alpha=0.18)
    ax.axhline(50, color=ORANGE, lw=2, ls="--")
    ax.text(10, 45, "slab z 0–50: contains the specimen", color=INK, fontsize=12, fontweight="bold", va="bottom",
            bbox=dict(boxstyle="round", fc="white", ec=ORANGE, alpha=0.9))
    ax.text(10, 140, "z 50–150: empty ice, noise, reconstruction artefacts", color="white", fontsize=11, va="bottom")
    ax.set_title("Real side view of the medium-mag tomogram (x–z, averaged over 120 y-slices)", loc="left", fontsize=12)
    ax.set_xlabel("x (voxels, 40 Å)")
    ax.set_ylabel("z")
    ax = axs[1]
    ax.axis("off")
    ax.text(0, 0.95, "Slab projection", fontsize=13, fontweight="bold", va="top")
    ax.text(0, 0.78, r"$P(y,x)=\sum_{z=0}^{50} V_m(z,y,x)$", fontsize=17, va="top")
    ax.text(0, 0.57, "Summing only the specimen slices raises contrast:\n"
            "margin 8.7 → 12.0 z (whole volume → slab).", fontsize=11, color=INK2, va="top")
    ax.text(0, 0.33, "Band-pass (difference of Gaussians)", fontsize=13, fontweight="bold", va="top")
    ax.text(0, 0.18, r"$f_{bp}=G_{\sigma_1}\ast f-G_{\sigma_2}\ast f$", fontsize=17, va="top")
    ax.text(0, 0.02, "removes noise and slow intensity gradients", fontsize=11, color=INK2, va="top")
    save(fig, "poster_slab.png")


# ------------------------------------------------------------------ 4. FFT masked NCC + 5. fusion / margin (real maps)
def search_and_fusion(med, high, r003):
    from hackathon_alignment.align import coarse_search_2d, downsample
    from hackathon_alignment.channels import fuse, intensity, membrane, project, zscore_map

    sc = np.array([11.0 / 40.0] * 3) * r003["relative_scale"]
    t2d = project(downsample(high, sc))
    L = project(med, (0, 50))
    ang = [r003["in_plane_angle_deg"]]
    ti, tm = intensity(t2d), membrane(t2d)
    ci = coarse_search_2d(intensity(L), ti, ang)
    cm = coarse_search_2d(membrane(L), tm, ang)
    rad = ci["radius"]
    Zi, Zm = zscore_map(ci["best_map"]), zscore_map(cm["best_map"])
    F = fuse([ci["best_map"], cm["best_map"]])

    # 4. NCC concept
    fig = plt.figure(figsize=(15, 5.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.42], width_ratios=[1, 1, 1.6, 1.6], hspace=0.15, wspace=0.12)
    yy, xx = np.indices(ti.shape)
    cyx = (np.array(ti.shape) - 1) / 2
    disc = (yy - cyx[0]) ** 2 + (xx - cyx[1]) ** 2 <= rad ** 2
    a0 = fig.add_subplot(gs[0, 0]); a0.imshow(np.where(disc, ti, np.nan), cmap="gray"); a0.set_title("template t (ts_003)", fontsize=11, loc="left")
    a1 = fig.add_subplot(gs[0, 1]); a1.imshow(disc, cmap="gray", vmin=0, vmax=1); a1.set_title("disc mask m (n pixels)", fontsize=11, loc="left")
    a2 = fig.add_subplot(gs[0, 2]); a2.imshow(flat(L, 30), cmap="gray"); a2.set_title("medium slab image f (1122²)", fontsize=11, loc="left")
    a3 = fig.add_subplot(gs[0, 3])
    full = np.full(L.shape, np.nan); full[rad:rad + ci["best_map"].shape[0], rad:rad + ci["best_map"].shape[1]] = ci["best_map"]
    sm3 = gaussian_filter(np.nan_to_num(full), 3)
    a3.imshow(sm3, cmap="magma", vmin=0, vmax=0.35 * sm3.max())
    iy, ix = np.unravel_index(np.nanargmax(full), full.shape)
    a3.plot(ix, iy, "o", mfc="none", mec="white", ms=16, mew=2)
    a3.set_title("NCC(u) for every position u", fontsize=11, loc="left")
    for a in (a0, a1, a2, a3):
        a.axis("off")
    ax = fig.add_subplot(gs[1, :]); ax.axis("off")
    ax.text(0.0, 0.85, r"$\mathrm{NCC}(\mathbf{u})=\dfrac{\sum_p m(p)\,\tilde t(p)\,f(\mathbf{u}+p)}{\|\tilde t\|\,\sqrt{S_2(\mathbf{u})-S_1(\mathbf{u})^2/n}}$",
            fontsize=17, va="top")
    ax.text(0.42, 0.85, r"$S_1=\sum_p m\,f(\mathbf{u}+p),\quad S_2=\sum_p m\,f^2(\mathbf{u}+p)$", fontsize=15, va="top")
    ax.text(0.42, 0.35, r"every sum is a correlation:  $f\star g=\mathcal{F}^{-1}\{\mathcal{F}\{f\}\cdot\overline{\mathcal{F}\{g\}}\}$  →  $O(N\log N)$ for all $N$ positions",
            fontsize=13.5, va="top", color=INK2)
    save(fig, "poster_ncc.png")

    # 5. fusion and margin
    def crop(m):
        return m
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.0))
    fig.subplots_adjust(bottom=0.12, wspace=0.05)
    for a, Z, name in zip(axs, [Zi, Zm, F], ["intensity  $Z_1$", "membrane  $Z_2$", r"fused  $S=\frac{1}{K}\sum_k Z_k$"]):
        z = np.where(np.isfinite(Z), Z, np.nan)
        zs = gaussian_filter(np.nan_to_num(z), 3)
        a.imshow(zs, cmap="magma", vmin=0, vmax=zs.max() * 0.35)
        iy, ix = np.unravel_index(np.nanargmax(z), z.shape)
        best = z[iy, ix]
        zz = z.copy()
        zz[max(0, iy - rad):iy + rad + 1, max(0, ix - rad):ix + rad + 1] = np.nan
        jy, jx = np.unravel_index(np.nanargmax(zz), zz.shape)
        a.plot(ix, iy, "o", mfc="none", mec="#7CFC00", ms=18, mew=2.5)
        a.plot(jx, jy, "s", mfc="none", mec="white", ms=16, mew=2)
        a.add_patch(Rectangle((ix - rad, iy - rad), 2 * rad, 2 * rad, fill=False, ec="#7CFC00", lw=1, ls=":"))
        a.set_title(name, fontsize=14, loc="left")
        a.text(0.02, 0.03, f"best {best:.1f} z · runner-up {zz[jy, jx]:.1f} z\nmargin Δ = {best - zz[jy, jx]:.1f} z",
               transform=a.transAxes, color="white", fontsize=12, va="bottom",
               bbox=dict(boxstyle="round", fc="black", alpha=0.55, ec="none"))
        a.axis("off")
    fig.text(0.01, 0.06, r"$Z_k(\mathbf{u})=\dfrac{S_k(\mathbf{u})-\mu_k}{\sigma_k}$" + "      " +
             r"$\Delta=S(\mathbf{u}_1)-\max_{\|\mathbf{u}-\mathbf{u}_1\|>r}S(\mathbf{u})$" +
             "      green circle = best, white square = runner-up outside one template radius (dotted box)", fontsize=14, va="top")
    save(fig, "poster_fusion.png")
    return L


# ------------------------------------------------------------------ 6. membrane / Hessian (real profile)
def hessian_fig(med, fused):
    from skimage.feature import hessian_matrix, hessian_matrix_eigvals
    from hackathon_alignment.channels import membrane

    M = np.asarray(fused["011"]["matrix"])
    cy, cx = (M @ np.array([33.5, 275.5, 275.5, 1]))[1:3]
    sl = med[8:28].mean(0)
    c = sl[int(cy) - 110:int(cy) + 110, int(cx) - 200:int(cx) + 20].astype(np.float64)
    c = (c - gaussian_filter(c, 15))
    sm = gaussian_filter(c, 1.5)
    H = hessian_matrix(c, sigma=1.5, order="rc", use_gaussian_derivatives=False)
    ev = hessian_matrix_eigvals(H)  # ev[0] >= ev[1]
    lam1 = ev[0] * 1.5 ** 2
    R = membrane(c.astype(np.float32))
    lam1i = np.where(np.abs(np.indices(lam1.shape) - np.array(lam1.shape)[:, None, None] / 2).max(0) < 80, lam1, -np.inf)
    py, px = np.unravel_index(np.argmax(lam1i), lam1.shape)
    hrr, hrc, hcc = H[0][py, px], H[1][py, px], H[2][py, px]
    w, V = np.linalg.eigh(np.array([[hrr, hrc], [hrc, hcc]]))
    n = V[:, np.argmax(w)]
    s = np.linspace(-14, 14, 120)
    prof = map_coordinates(sm, [py + s * n[0], px + s * n[1]], order=1)
    fig = plt.figure(figsize=(15, 5.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.3, 1.25], wspace=0.25)
    a = fig.add_subplot(gs[0]); a.imshow(flat(c, 12), cmap="gray"); a.set_title("medium slab (real crop)", loc="left", fontsize=11)
    a.plot([px - 14 * n[1], px + 14 * n[1]], [py - 14 * n[0], py + 14 * n[0]], color=ORANGE, lw=2.5)
    a.axis("off")
    a = fig.add_subplot(gs[1]); a.imshow(np.clip(R, np.percentile(R, 50), np.percentile(R, 99.5)), cmap="gray"); a.set_title(r"ridge response $R(p)$", loc="left", fontsize=11)
    a.axis("off")
    a = fig.add_subplot(gs[2])
    a.plot(s, prof, color=INK, lw=2, label="intensity across the line")
    a2 = a.twinx()
    from scipy.ndimage import gaussian_filter1d

    d2 = gaussian_filter1d(prof, 6, order=2) / (s[1] - s[0]) ** 2
    a2.plot(s, d2, color=ORANGE, lw=2, ls="--", label=r"curvature $\partial^2 f/\partial n^2$")
    a2.axhline(0, color=GRID, lw=1)
    a2.spines["right"].set_visible(True)
    a.set_xlabel("distance across membrane (pixels)")
    a.set_title("dark line ⇒ curvature across it is large and positive", loc="left", fontsize=11)
    a.legend(loc="lower left", frameon=False, fontsize=9)
    a2.legend(loc="lower right", frameon=False, fontsize=9)
    a = fig.add_subplot(gs[3]); a.axis("off")
    a.text(0, 0.98, "Hessian ridge measure (Sato-type)", fontsize=12.5, fontweight="bold", va="top")
    a.text(0, 0.82, r"$H_\sigma=\sigma^2\,(\,f_{yy},\ f_{yx}\ ;\ f_{xy},\ f_{xx}\,)$", fontsize=16, va="top")
    a.text(0, 0.55, r"$\lambda_{1,2}=\frac{f_{yy}+f_{xx}}{2}\pm\sqrt{\left(\frac{f_{yy}-f_{xx}}{2}\right)^2+f_{xy}^2}$", fontsize=14, va="top")
    a.text(0, 0.33, r"$R(p)=\max_{\sigma\in\{1,1.5,2\}}\max(\lambda_1,0)$", fontsize=15, va="top")
    a.text(0, 0.13, "λ₁ ≫ 0, λ₂ ≈ 0 → a line\nσ² makes scales comparable", fontsize=11, color=INK2, va="top")
    save(fig, "poster_membrane.png")


# ------------------------------------------------------------------ 7. joint fit (real free-fit parameters)
def jointfit(free, shared):
    used = {ts(k) for k in shared["used"]}
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.0), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    for t, v in free.items():
        a = v["in_plane_angle_deg"] % 360
        col = "#0aac23" if t in used else ("#9aa3ab" if a < 10 else "#dc3c3d")
        ax.scatter(a, v["ncc"], s=80, color=col, edgecolor="white", lw=1.5, zorder=3)
        dy = {"009": 0.006, "003": -0.004, "013": 0.005, "010": -0.006}.get(t, 0) if a < 10 else 0
        ax.text(a + 6, v["ncc"] + dy, t, fontsize=9, color=INK2, va="center")
    ax.set_xlim(-15, 360)
    ax.set_xlabel("free-fit in-plane angle θ (degrees)")
    ax.set_ylabel("free-fit 3D NCC")
    ax.set_title("Free fit: 4 tomograms find a wrong angle", loc="left", fontsize=12)
    ax.grid(color=GRID)
    ax = axs[1]
    a0, s0 = shared["angle"], shared["rel_scale"]
    ax.axvspan(a0 - 3, a0 + 3, color="#dbe9fa", alpha=0.6, zorder=0)
    ax.axhspan(s0 * 0.985, s0 * 1.015, color="#dbe9fa", alpha=0.6, zorder=0)
    for t, v in free.items():
        a = v["in_plane_angle_deg"] % 360
        if a > 10:
            continue
        col = "#0aac23" if t in used else "#9aa3ab"
        ax.scatter(a, v["relative_scale"], s=90, color=col, edgecolor="white", lw=1.5, zorder=3)
        off = {"009": (0.01, -0.0016), "013": (0.02, -0.0016)}.get(t, (0.02, 0.0006))
        ax.text(a + off[0], v["relative_scale"] + off[1], t, fontsize=9, color=INK2)
    ax.errorbar(a0, s0, xerr=shared["angle_sd"], yerr=shared["rel_scale_sd"], fmt="*", ms=18, color=BLUE, capsize=5, zorder=4)
    ax.text(0.55, 1.013, r"shared prior (star): $\theta=1.07^\circ\pm0.17^\circ$, $\rho=1.035\pm0.003$", color=BLUE, fontsize=11)
    ax.set_xlabel("θ (degrees)")
    ax.set_ylabel("relative scale ρ")
    ax.set_xlim(0.5, 1.4)
    ax.set_title("Near-correct fits: confident ones (green) define the prior", loc="left", fontsize=12)
    ax.grid(color=GRID)
    ax.text(0.52, s0 * 1.0125, "joint-fit search window: θ ± 3°, ρ ± 1.5%", fontsize=9.5, color=BLUE, va="top")
    fig.text(0.01, -0.06, r"$\theta_{-i}=\mathrm{median}_{\,j\in C,\,j\neq i}\;\theta_j$  (same for $\varphi_y,\varphi_x,\rho$):  "
             "the tomogram being fitted never contributes to its own prior.  Result: 9 → 12 of 14 placed.", fontsize=13, va="top")
    save(fig, "poster_jointfit.png")


# ------------------------------------------------------------------ 8. stability (real restart distances)
def stability(fused):
    fig, ax = plt.subplots(figsize=(14, 4.4))
    order = sorted(fused, key=lambda t: (["reliable", "uncertain", "unreliable"].index(fused[t]["reliability"]), t))
    rng = np.random.default_rng(0)
    for i, t in enumerate(order):
        v = fused[t]
        col, _, mk = STATUS[v["reliability"]]
        d = np.asarray(v["extra"]["restart_distances_vox"], float) * 4.0
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), np.maximum(d, 0.01), s=45, color=col, alpha=0.75, marker=mk, edgecolor="white", lw=0.8)
        ax.plot([i - 0.3, i + 0.3], [max(np.median(d), 0.01)] * 2, color=INK, lw=2.5)
    ax.axhline(4.0, color=INK2, ls="--", lw=1.5)
    ax.text(len(order) - 0.5, 4.6, "limit: 1 medium-mag voxel (4 nm)", ha="right", fontsize=10.5, color=INK2)
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)), [f"{t}\n{fused[t]['reliability'][:5]}" for t in order], fontsize=9.5)
    ax.set_ylabel("restart displacement (nm, log)")
    ax.set_title("Perturbed restarts: each dot = one re-fit from a nudged start; bar = median (the stability score)", loc="left", fontsize=12)
    ax.grid(axis="y", color=GRID)
    fig.text(0.01, -0.05, r"stability $=\mathrm{median}_r\; d(M^*,M_r)$,   nudges: θ ± 3°, tilts ± 2°, shifts ± 2 vox, scale ± 2%", fontsize=13, va="top")
    save(fig, "poster_stability.png")


# ------------------------------------------------------------------ 9. reliability decision (real)
def labels(fused):
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.0), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    for t, v in fused.items():
        col, _, mk = STATUS[v["reliability"]]
        stab_ok = v["stability_median_vox"] <= 1.0
        ax.scatter(v["candidate_margin"], v["ncc"], s=170, marker=mk, color=col if stab_ok else "white", edgecolor=col, lw=2.2, zorder=3)
        dx, dy = (-1.45, 0.006) if t == "010" else (0.35, 0.008)  # 010 and 011 sit on top of each other
        ax.text(v["candidate_margin"] + dx, v["ncc"] + dy, t, fontsize=10, color=INK2)
    ax.axvline(4.0, color=INK2, ls="--")
    ax.axhline(0.2, color=INK2, ls="--")
    ax.text(4.2, 0.47, "margin ≥ 4 z", fontsize=10, color=INK2)
    ax.text(14, 0.205, "NCC ≥ 0.2", fontsize=10, color=INK2, va="bottom")
    ax.set_xlabel("margin Δ over the runner-up position (z)")
    ax.set_ylabel("final 3D NCC")
    ax.set_title("Filled = restarts agree (≤ 1 voxel); hollow = they do not", loc="left", fontsize=12)
    ax.grid(color=GRID)
    ax = axs[1]
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    box(ax, 0.2, 6.45, 9.6, 3.45, "Four questions per tomogram", ["1  Do the volumes correlate?   NCC ≥ 0.2", "2  Is the position unique?   Δ ≥ 4 z", "3  Is it reproducible?   restart median ≤ 1 voxel", "4  Does the CNN agree?   its best spot ≤ 16 nm away"], fs=12, step=0.62, top=0.95)
    for (y, lab, txt) in [(4.9, "reliable", "all four yes  →  9 tomograms"), (3.2, "uncertain", "two of 1–3, or 4 fails  →  4"), (1.5, "unreliable", "fewer  →  1 (candidate only)")]:
        col = STATUS[lab][0]
        ax.add_patch(FancyBboxPatch((0.2, y), 9.6, 1.35, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white", ec=col, lw=2.5))
        ax.text(0.5, y + 0.67, lab, fontsize=13, fontweight="bold", color=INK, va="center")
        ax.text(3.6, y + 0.67, txt, fontsize=12, color=INK2, va="center")
    ax.text(0.2, 0.6, "The 4 z threshold was chosen after seeing the data\n(placed: 7.1–19.1 z; ts_008: 2.8 z).", fontsize=10, color=INK2, style="italic", va="center")
    save(fig, "poster_labels.png")


# ------------------------------------------------------------------ 10. accuracy across reconstructions (real)
def crossrec(fused, raw, dec):
    from hackathon_alignment.align import corner_distance

    order = sorted(fused, key=lambda t: max(corner_distance(np.asarray(fused[t]["matrix"]), np.asarray(X[t]["matrix"]), HIGH_SHAPE) for X in (raw, dec)))
    fig, ax = plt.subplots(figsize=(14, 4.6))
    for i, t in enumerate(order):
        col = STATUS[fused[t]["reliability"]][0]
        dr = corner_distance(np.asarray(fused[t]["matrix"]), np.asarray(raw[t]["matrix"]), HIGH_SHAPE) * 4
        dd = corner_distance(np.asarray(fused[t]["matrix"]), np.asarray(dec[t]["matrix"]), HIGH_SHAPE) * 4
        ax.plot([i, i], [min(dr, dd), max(dr, dd)], color=col, lw=3, alpha=0.6)
        ax.scatter(i, dr, s=80, color=BLUE, edgecolor="white", zorder=3, label="raw vs IsoNet" if i == 0 else None)
        ax.scatter(i, dd, s=80, marker="D", color=ORANGE, edgecolor="white", zorder=3, label="deconvolved vs IsoNet" if i == 0 else None)
    ax.axhspan(0.1, 4, color="#e2f5e5", zorder=0)
    ax.text(0, 4.4, "≤ 1 medium-mag voxel (4 nm)", fontsize=10.5, color="#0a7a1a")
    ax.set_yscale("log")
    ax.set_ylim(0.3, 120)
    ax.set_xticks(range(len(order)), [f"{t}\n{fused[t]['reliability'][:5]}" for t in order], fontsize=9.5)
    for lbl, t in zip(ax.get_xticklabels(), order):
        lbl.set_color(STATUS[fused[t]["reliability"]][0] if fused[t]["reliability"] != "uncertain" else "#b07a00")
    ax.set_ylabel("worst-corner displacement (nm, log)")
    ax.set_title("Same pipeline on independently processed reconstructions: how far does each placement move?", loc="left", fontsize=12)
    ax.legend(frameon=False, loc="upper left", fontsize=10.5)
    ax.grid(axis="y", color=GRID)
    fig.text(0.01, -0.05, "reliable 0.4–1.8 nm (all ≤ ½ voxel)  ·  uncertain 4.1–10.6 nm  ·  unreliable 8.5 nm"
             "   (precision, not ground truth)", fontsize=12.5, va="top")
    save(fig, "poster_crossrec.png")


# ------------------------------------------------------------------ 11. learned channel
def learned():
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.9)
    ax.axis("off")
    box(ax, 0.1, 3.1, 2.3, 1.6, "template T", ["high-mag, 48²"], fs=10.5)
    box(ax, 0.1, 0.5, 2.3, 1.6, "search S", ["medium, 112²"], fs=10.5)
    box(ax, 3.1, 3.1, 2.5, 1.6, r"encoder $\varphi_h$", ["4 conv, width 32", "dilations 1,2,4,2", "→ 8 channels"], fc="#dbe9fa", ec=BLUE, fs=10.5)
    box(ax, 3.1, 0.5, 2.5, 1.6, r"encoder $\varphi_l$", ["same design,", "separate weights"], fc="#dbe9fa", ec=BLUE, fs=10.5)
    box(ax, 6.4, 1.8, 2.5, 1.6, "correlate", [r"$\varphi_h(T)\star\varphi_l(S)$", "65 × 65 offsets"], fc="#fde3d6", ec=ORANGE, fs=10.5)
    box(ax, 9.6, 1.8, 2.3, 1.6, "softmax + CE", ["true offset j*", "loss = −log p(j*)"], fc="#e2f5e5", ec="#0aac23", fs=10.5)
    arrow(ax, (2.4, 3.9), (3.1, 3.9)); arrow(ax, (2.4, 1.3), (3.1, 1.3))
    arrow(ax, (5.6, 3.9), (6.4, 3.0)); arrow(ax, (5.6, 1.3), (6.4, 2.2)); arrow(ax, (8.9, 2.6), (9.6, 2.6))
    ax.text(0.1, 5.85, r"$\ell_j=4\,e^{\log\tau}\cdot z\!\left((\varphi_h(T)\star\varphi_l(S))_j\right),\qquad p_j=e^{\ell_j}/\sum_{j'}e^{\ell_{j'}}$", fontsize=14, va="top")
    ax.text(6.4, 0.9, "trained on the 8 reliable placements;\ntested only on tomograms it never saw", fontsize=10, color=INK2, va="top")
    ax = axs[1]
    names = ["intensity", "membrane", "learned", "fused\n(classical)", "fused\n+ learned"]
    vals = [12.0, 15.4, 6.6, 17.8, 17.5]
    cols = ["#c2c2c2", "#c2c2c2", BLUE, ORANGE, "#f9b08a"]
    ax.barh(names[::-1], vals[::-1], color=cols[::-1], height=0.6)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.3, i, f"{v:.1f}", va="center", fontsize=11)
    ax.set_xlabel("mean margin Δ (z), 12 held-out tomograms")
    ax.set_title("Finds all 12, but weaker; no gain when fused", loc="left", fontsize=12)
    ax.set_xlim(0, 21)
    save(fig, "poster_learned.png")


# ------------------------------------------------------------------ 12. occupied-area exclusion (schematic)
def occupied():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.0), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    ax.set_xlim(-0.2, 2.8)
    ax.set_ylim(-0.2, 2.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0.3), 1.4, 1.4, fc="#e2f5e5", ec="#0aac23", lw=2.5))
    ax.text(0.45, 1.0, "placed\n(occupied)", ha="center", va="center", fontsize=11)
    ax.add_patch(Rectangle((0.95, 0.55), 1.4, 1.4, fc="none", ec="#dc3c3d", lw=2.5, ls="--"))
    ax.add_patch(Rectangle((0.95, 0.55), 0.45, 1.15, fc="#dc3c3d", alpha=0.25, ec="none"))
    ax.text(1.65, 2.05, "candidate u", ha="center", fontsize=11, color="#dc3c3d")
    ax.annotate("", xy=(1.4, 0.15), xytext=(0.95, 0.15), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(1.17, 0.0, "overlap", ha="center", fontsize=10)
    ax = axs[1]
    ax.axis("off")
    ax.text(0, 0.95, "No area is imaged twice at high magnification", fontsize=12.5, fontweight="bold", va="top")
    ax.text(0, 0.72, r"$o(\mathbf{u})=\prod_{a\in\{y,x\}}\max\!\left(0,\;1-\dfrac{|u_a-o_a|}{w}\right)$", fontsize=16, va="top")
    ax.text(0, 0.38, r"exclude $\mathbf{u}$ if $o(\mathbf{u})>0.25$ for any confidently placed footprint", fontsize=13, va="top")
    ax.text(0, 0.18, "w = footprint side. On this dataset it changes nothing (safeguard).", fontsize=11, color=INK2, va="top")
    save(fig, "poster_occupied.png")


def mind_ngf(med, high, r003, abl_csv):
    import pandas as pd
    from scipy.ndimage import binary_erosion

    from hackathon_alignment.align import _sample, bandpass, downsample, ncc, ngf_similarity, standardize, voxel_size_zyx
    from hackathon_alignment.channels import mind, project

    fig = plt.figure(figsize=(15, 8.0))
    gs = fig.add_gridspec(2, 6, height_ratios=[0.8, 1.05], hspace=0.3, wspace=0.35)
    M = np.asarray(r003["matrix"])
    cy, cx = (M @ np.array([33.5, 275.5, 275.5, 1]))[1:3].astype(int)
    L = project(med, (0, 50))[cy - 80:cy + 80, cx - 80:cx + 80]
    D = mind(L)
    a = fig.add_subplot(gs[0, 0]); a.imshow(flat(L, 20), cmap="gray"); a.set_title("slab crop (ts_003 area)", loc="left", fontsize=10.5); a.axis("off")
    for k, (lab, ax_i) in enumerate(zip([r"$r=(0,+2)$", r"$r=(+2,0)$", r"$r=(0,-2)$", r"$r=(-2,0)$"], range(1, 5))):
        a = fig.add_subplot(gs[0, ax_i]); a.imshow(D[k], cmap="viridis"); a.set_title("MIND " + lab, loc="left", fontsize=10.5); a.axis("off")
    a = fig.add_subplot(gs[0, 5]); a.axis("off")
    a.text(0, 1.0, "MIND descriptor", fontsize=12.5, fontweight="bold", va="top")
    a.text(0, 0.83, r"$D(p,r)=G_\sigma\ast\left(f(p)-f(p+r)\right)^2$", fontsize=12, va="top")
    a.text(0, 0.63, r"$V(p)=\frac{1}{4}\sum_r D(p,r)$", fontsize=12, va="top")
    a.text(0, 0.43, r"$\mathrm{MIND}(p,r)=e^{-D(p,r)/V(p)}$", fontsize=12, va="top")
    a.text(0, 0.22, "structure, not brightness:\nsame result if contrast is\ninverted or rescaled", fontsize=10, color=INK2, va="top")

    df = pd.read_csv(abl_csv)
    t = df[df.reliability != "unreliable"].groupby("channel").margin_z.mean()
    keys = ["intensity_slab", "membrane_slab", "mind_slab", "fused_slab", "fused3_slab"]
    names = ["intensity", "membrane", "MIND", "int + mem\n(current)", "int + mem\n+ MIND"]
    a = fig.add_subplot(gs[1, :3])
    cols = ["#c2c2c2", "#c2c2c2", "#0aac23", ORANGE, "#0a7a1a"]
    a.barh(names[::-1], [t[k] for k in keys][::-1], color=cols[::-1], height=0.6)
    for i, k in enumerate(keys[::-1]):
        a.text(t[k] + 0.3, i, f"{t[k]:.1f}", va="center", fontsize=11)
    a.set_xlim(0, 27)
    a.set_xlabel("mean margin Δ (z), 12 placed tomograms, slab z 0–50")
    a.set_title("2D comparison script: MIND widens the margin (all 12 found)", loc="left", fontsize=12)

    # NGF vs NCC around the solution (ts_003)
    hp = None
    vl = np.array([40.0, 40.0, 40.0])
    sc = np.array([11.0, 11.0, 11.0]) / vl
    tm = downsample(high, sc)
    c = (np.array(tm.shape) - 1) / 2
    tm = standardize(bandpass(tm, 1.0, 10))
    vol = standardize(bandpass(med[:, cy - 120:cy + 120, cx - 120:cx + 120], 1.0, 10))
    A = M[:3, :3] @ np.diag(1 / sc)
    t0 = (M @ np.r_[c / sc, 1])[:3] - np.array([0, cy - 120, cx - 120])
    shifts = np.arange(-10, 10.5, 1.0)
    vals = []
    for dx in shifts:
        v = _sample(vol, A, t0 + np.array([0, 0, dx]), c, tm.shape)
        m = np.isfinite(v)
        vals.append((ncc(v[m], tm[m]), ngf_similarity(v, tm, binary_erosion(m))))
    vals = np.asarray(vals)
    far = np.abs(shifts) >= 6
    a = fig.add_subplot(gs[1, 3:])
    for j, (lab, col, ls) in enumerate([("NCC", BLUE, "-"), ("NGF", "#0aac23", "--")]):
        z = (vals[:, j] - vals[far, j].mean()) / vals[far, j].std()
        a.plot(shifts * 4, z, color=col, ls=ls, lw=2.2, marker="o", ms=4, label=f"{lab} (raw {vals[10, j]:.3f} at 0)")
    a.axhline(0, color=GRID)
    a.set_xlabel("shift from the solution along x (nm)")
    a.set_ylabel("score in units of its off-target spread")
    a.set_title("3D: NGF also peaks at the solution (ts_003)", loc="left", fontsize=12)
    a.legend(frameon=False, fontsize=10, loc="upper right")
    fig.text(0.01, 0.0, r"NGF $=\mathrm{mean}_p\,\frac{(\nabla v\cdot\nabla t)^2}{(|\nabla v|^2+\varepsilon_v^2)(|\nabla t|^2+\varepsilon_t^2)}$"
             r"      objective $J=(1-w)\,z_{\mathrm{NCC}}+w\,z_{\mathrm{NGF}}$, $w=0.5$, z-scores from 16 off-target poses per tomogram",
             fontsize=13, va="top")
    save(fig, "poster_mind_ngf.png")


def ngf_effect(old, new):
    """Worst-case cross-reconstruction shift per tomogram, before (intensity + membrane, NCC) and after (MIND + NGF)."""
    from hackathon_alignment.align import corner_distance

    def worst(v, t):
        return max(corner_distance(np.asarray(v["isonet"][t]["matrix"]), np.asarray(v[k][t]["matrix"]), HIGH_SHAPE) * 4
                   for k in ("raw", "deconv"))
    lab = {t: new["isonet"][t]["reliability"] for t in new["isonet"]}
    order = sorted(lab, key=lambda t: (["reliable", "uncertain", "unreliable"].index(lab[t]), worst(new, t)))
    fig, ax = plt.subplots(figsize=(14, 4.8))
    for i, t in enumerate(order):
        a, b = worst(old, t), worst(new, t)
        col = STATUS[lab[t]][0]
        ax.annotate("", xy=(i, b), xytext=(i, a), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2, alpha=0.85))
        ax.scatter(i, a, s=60, color="white", edgecolor="#9aa3ab", lw=1.8, zorder=3, label="before (intensity + membrane, NCC)" if i == 0 else None)
        ax.scatter(i, b, s=80, color=col, edgecolor="white", zorder=4, label="after (+ MIND, NCC + NGF)" if i == 0 else None)
    ax.axhspan(0.1, 4, color="#e2f5e5", zorder=0)
    ax.text(len(order) - 0.6, 3.3, "≤ 1 medium-mag voxel (4 nm)", ha="right", fontsize=10.5, color="#0a7a1a")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 120)
    ax.set_xticks(range(len(order)), [f"{t}\n{lab[t][:5]}" for t in order], fontsize=9.5)
    ax.set_ylabel("worst shift, raw or deconvolved vs IsoNet (nm, log)")
    ax.set_title("Adding NGF to the 3D score: the independently processed reconstructions agree much better", loc="left", fontsize=12)
    ax.legend(frameon=False, loc="upper left", fontsize=10.5)
    ax.grid(axis="y", color=GRID)
    fig.text(0.01, -0.05, "median worst shift:  reliable 3.3 → 1.6 nm  ·  uncertain 37 → 8.9 nm  ·  unreliable 52 → 34 nm"
             "   (MIND alone changes nothing; NGF does the work)", fontsize=12.5, va="top")
    save(fig, "poster_ngf_effect.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--medium", required=True)
    p.add_argument("--high-dir", required=True)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from hackathon_alignment.utils import get_mrc_stack

    fused = load("results/joint_final_isonet")
    raw, dec = load("results/joint_final_raw"), load("results/joint_final_deconv")
    free = load("results/v5_free_isonet")
    shared = json.loads(Path("results/joint_final_isonet/shared_parameters.json").read_text())
    med = np.asarray(get_mrc_stack(a.medium), np.float32)
    high = np.asarray(get_mrc_stack(str(next(Path(a.high_dir).glob("*ts_003_*.mrc")))), np.float32)

    workflow()
    transform()
    slab(med)
    search_and_fusion(med, high, fused["003"])
    hessian_fig(med, fused)
    jointfit(free, shared)
    stability(fused)
    labels(fused)
    crossrec(fused, raw, dec)
    learned()
    occupied()
    mind_ngf(med, high, fused["003"], "results/ablation/ablation_2d_mind.csv")
    ngf_effect({"isonet": load("results/joint_fused_isonet"), "raw": load("results/joint_fused_raw"),
                "deconv": load("results/joint_fused_deconv")}, {"isonet": fused, "raw": raw, "deconv": dec})


if __name__ == "__main__":
    main()

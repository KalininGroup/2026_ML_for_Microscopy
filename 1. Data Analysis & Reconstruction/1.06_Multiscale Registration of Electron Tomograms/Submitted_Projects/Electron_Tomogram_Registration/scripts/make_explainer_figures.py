"""Plain-language explainer figures for the overview deck (docs/overview.pptx).

Writes into --out: zoom.png, search.png, membrane.png, seam.png, footprints.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
from scipy.ndimage import gaussian_filter

from hackathon_alignment.align import coarse_search_2d, downsample, voxel_size_zyx
from hackathon_alignment.channels import fuse, intensity, membrane, project
from hackathon_alignment.utils import get_mrc_stack

INK, INK2, ORANGE, BLUE = "#0b0b0b", "#5c5c5c", "#f47230", "#257de0"
STATUS = {"reliable": ("#0aac23", "-"), "uncertain": ("#fbb315", (0, (3, 1.5))), "unreliable": ("#dc3c3d", ":")}


def flat(img, s=25):
    img = img - gaussian_filter(img, s)
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / (hi - lo), 0, 1)


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.02, transparent=False, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--medium", required=True)
    p.add_argument("--high-dir", required=True)
    p.add_argument("--fused", default="results/joint_final_isonet")
    p.add_argument("--tomo", default="003")
    p.add_argument("--out", default="docs/figures")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    res = json.loads((Path(a.fused) / "results.json").read_text())
    key = next(k for k in res if f"ts_{a.tomo}_" in k)
    r = res[key]
    M = np.asarray(r["matrix"])
    med = np.asarray(get_mrc_stack(a.medium), np.float32)
    high_path = next(Path(a.high_dir).glob(f"*ts_{a.tomo}_*.mrc"))
    high = np.asarray(get_mrc_stack(str(high_path)), np.float32)
    hz, hy, hx = high.shape
    cy, cx = (M @ np.array([(hz - 1) / 2, (hy - 1) / 2, (hx - 1) / 2, 1]))[1:3]
    slab = med[8:28].mean(0)

    # 1. zoom: the same place at two magnifications
    side = 1.0 * hy * float(np.linalg.norm(M[1, :3]))
    y0, x0 = int(cy - side / 2), int(cx - side / 2)
    crop = slab[y0:y0 + int(side), x0:x0 + int(side)]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1, 1]})
    ax[0].imshow(flat(slab), cmap="gray")
    ax[0].add_patch(plt.Rectangle((x0, y0), side, side, fill=False, ec=ORANGE, lw=2.5))
    ax[1].imshow(flat(crop, 8), cmap="gray")
    ax[2].imshow(flat(high[hz // 2 - 5:hz // 2 + 5].mean(0), 40), cmap="gray")
    for t, x in zip(["Medium zoom: whole area", "Medium zoom: the orange square", "High zoom: same spot, ~4× more detail"], ax):
        x.set_title(t, fontsize=15, color=INK, loc="left")
        x.axis("off")
    save(fig, out / "zoom.png")

    # 2. search: score of every possible position
    v_h, v_l = voxel_size_zyx(str(high_path)), voxel_size_zyx(a.medium)
    sc = v_h / v_l * r["relative_scale"]
    t2d = project(downsample(high, sc))
    L = project(med, (0, 50))
    ang = [r["in_plane_angle_deg"]]
    ci = coarse_search_2d(intensity(L), intensity(t2d), ang)
    cm = coarse_search_2d(membrane(L), membrane(t2d), ang)
    fmap = fuse([ci["best_map"], cm["best_map"]])
    rad = ci["radius"]
    full = np.full(L.shape, np.nan)
    full[rad:rad + fmap.shape[0], rad:rad + fmap.shape[1]] = fmap
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.6))
    ax[0].imshow(flat(slab), cmap="gray")
    ax[0].set_title("Where could the small tomogram be?", fontsize=15, loc="left")
    iy, ix = np.unravel_index(np.nanargmax(full), full.shape)
    show = gaussian_filter(np.nan_to_num(full, nan=0.0), 3)
    ax[1].imshow(show, cmap="magma", vmin=0, vmax=0.5 * show.max())
    ax[1].annotate("best match", (ix, iy), xytext=(ix - 420, iy - 120), color="white", fontsize=15,
                   arrowprops=dict(arrowstyle="->", color="white", lw=2))
    ax[1].set_title("Match score for every position (bright = good)", fontsize=15, loc="left")
    for x in ax:
        x.axis("off")
    save(fig, out / "search.png")

    # 3. membrane filter
    c2 = slab[int(cy) - 160:int(cy) + 160, int(cx) - 160:int(cx) + 160]
    mem = membrane(c2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.6))
    ax[0].imshow(flat(c2, 10), cmap="gray")
    ax[0].set_title("Raw image", fontsize=15, loc="left")
    ax[1].imshow(np.clip(mem, np.percentile(mem, 50), np.percentile(mem, 99.5)), cmap="gray")
    ax[1].set_title("Membrane filter: only the outlines", fontsize=15, loc="left")
    for x in ax:
        x.axis("off")
    save(fig, out / "membrane.png")

    # 4. seam: pasted high-mag region inside the mosaic
    mos = mrcfile.mmap(str(Path(a.fused) / "aligned/mosaic_low_frame.mrc")).data
    lab = (np.asarray(mrcfile.mmap(str(Path(a.fused) / "aligned/mosaic_labels.mrc")).data[8:28]) > 0).any(0)
    key11 = next(k for k in res if "ts_011_" in k)
    M11 = np.asarray(res[key11]["matrix"])
    y11, x11 = (M11 @ np.array([(hz - 1) / 2, (hy - 1) / 2, (hx - 1) / 2, 1]))[1:3]
    s = 150
    sl = (slice(int(y11) - s, int(y11) + s), slice(int(x11) - s, int(x11) + s))
    img = np.asarray(mos[8:28]).mean(0)[sl]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.6))
    for x in ax:
        x.imshow(flat(img, 12), cmap="gray")
        x.axis("off")
    ax[1].contour(lab[sl], [0.5], colors=ORANGE, linewidths=2.5)
    ax[0].set_title("Mosaic", fontsize=15, loc="left")
    ax[1].set_title("Pasted region outlined", fontsize=15, loc="left")
    save(fig, out / "seam.png")

    # 5. footprints map, coloured by trust
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(flat(slab), cmap="gray")
    corners = np.array([[0, 0], [0, hx - 1], [hy - 1, hx - 1], [hy - 1, 0], [0, 0]], float)
    for k, v in res.items():
        Mk = np.asarray(v["matrix"])
        pts = np.array([(Mk @ np.array([(hz - 1) / 2, yy, xx, 1]))[1:3] for yy, xx in corners])
        col, ls = STATUS[v["reliability"]]
        ax.plot(pts[:, 1], pts[:, 0], color="white", lw=5)
        ax.plot(pts[:, 1], pts[:, 0], color=col, lw=3, ls=ls)
        ax.text(pts[:4, 1].mean(), pts[:4, 0].mean(), k.split("ts_")[1][:3], ha="center", va="center",
                fontsize=13, fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.axis("off")
    save(fig, out / "footprints.png")
    print("wrote", out)


if __name__ == "__main__":
    main()

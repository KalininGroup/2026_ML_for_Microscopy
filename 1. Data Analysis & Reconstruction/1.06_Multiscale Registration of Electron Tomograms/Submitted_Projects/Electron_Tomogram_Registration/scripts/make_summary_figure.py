"""Summary figure: where every high-mag tomogram sits in the medium-mag volume, coloured
by reliability, and how the joint fit changed each tomogram's match (NCC).

Example:
    python scripts/make_summary_figure.py --background mosaic_low_frame.mrc \
        --transforms results/joint_isonet/aligned/transforms.json \
        --joint results/joint_isonet/results.json --free results/v5_free_isonet/results.json \
        --out results/joint_isonet/summary_figure.png
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

# status palette (reliability is a state): colour is always paired with line style + text label
STATUS = {
    "reliable": dict(color="#0aac23", ls="-", text="reliable"),
    "uncertain": dict(color="#fbb315", ls="--", text="uncertain (position clear, precision 12–22 nm)"),
    "unreliable": dict(color="#dc3c3d", ls=":", text="unreliable (no clear best position)"),
}
INK, INK_2, GRID = "#0b0b0b", "#5c5c5c", "#e7e7e7"


def ts(name: str) -> str:
    return re.search(r"ts_\d+", name).group(0)


def outline_xy(M: np.ndarray, high_shape) -> np.ndarray:
    """Footprint (x, y) polygon in low-mag voxels: the high-mag volume's mid-z rectangle."""
    z = (high_shape[0] - 1) / 2
    ny, nx = high_shape[1] - 1, high_shape[2] - 1
    pts = np.array([[z, 0, 0, 1], [z, 0, nx, 1], [z, ny, nx, 1], [z, ny, 0, 1], [z, 0, 0, 1]], float)
    low = pts @ M.T
    return low[:, [2, 1]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--background", required=True, help="medium-mag (or mosaic) volume, .mrc")
    p.add_argument("--transforms", required=True)
    p.add_argument("--joint", required=True)
    p.add_argument("--free", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--slab", type=int, nargs=2, default=(8, 28), help="z range of the background slab")
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import mrcfile
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.ndimage import gaussian_filter

    tr = json.loads(Path(args.transforms).read_text())
    joint = json.loads(Path(args.joint).read_text())
    free = json.loads(Path(args.free).read_text())
    v_low_nm = tr["low_voxel_A_zyx"][1] / 10

    with mrcfile.mmap(args.background, permissive=True) as m:
        bg = np.asarray(m.data[args.slab[0]:args.slab[1]], np.float32).mean(0)
    bg = bg - gaussian_filter(bg, 40)  # flatten slow intensity gradients
    lo, hi = np.percentile(bg, [1, 99])

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig = plt.figure(figsize=(17, 9.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.32)
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    # ---- map
    ax.imshow(bg, cmap="gray", vmin=lo, vmax=hi, interpolation="lanczos")
    for name, t in tr["tomograms"].items():
        st = STATUS[joint[name]["reliability"]]
        xy = outline_xy(np.asarray(t["voxel_zyx_high_to_low"]), t["high_shape"])
        ax.plot(xy[:, 0], xy[:, 1], color="white", lw=4.5, solid_capstyle="round")  # surface ring
        ax.plot(xy[:, 0], xy[:, 1], color=st["color"], lw=2.2, ls=st["ls"])
        cx, cy = xy[:4].mean(0)
        ax.text(cx, cy, ts(name).replace("ts_", ""), ha="center", va="center", fontsize=11,
                fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    bar_px = 1000 / v_low_nm  # 1 µm
    H, W = bg.shape
    ax.plot([W - 60 - bar_px, W - 60], [H - 50, H - 50], color="white", lw=5,
            path_effects=[pe.withStroke(linewidth=8, foreground=INK)])
    ax.text(W - 60 - bar_px / 2, H - 75, "1 µm", ha="center", va="bottom", color="white", fontsize=12,
            fontweight="bold", path_effects=[pe.withStroke(linewidth=3, foreground=INK)])
    ax.set_xticks([])
    ax.set_yticks([])
    counts = {k: sum(r["reliability"] == k for r in joint.values()) for k in STATUS}
    ax.legend(handles=[Line2D([], [], color=s["color"], ls=s["ls"], lw=2.5, label=f"{s['text']}  ({counts[k]})")
                       for k, s in STATUS.items()],
              loc="upper left", bbox_to_anchor=(0, -0.01), ncol=1, frameon=False, fontsize=11)
    ax.set_title("High-mag tomograms (11 Å) placed in the medium-mag tomogram (40 Å)",
                 loc="left", fontsize=13, color=INK, pad=8)

    # ---- dumbbell: NCC first pass -> joint fit
    names = sorted(joint, key=ts)
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        f, j = free[n]["ncc"], joint[n]["ncc"]
        st = STATUS[joint[n]["reliability"]]
        ax2.plot([f, j], [yi, yi], color="#c2c2c2", lw=2, zorder=1)
        ax2.scatter([f], [yi], s=70, facecolor="white", edgecolor=INK_2, lw=1.5, zorder=2)
        ax2.scatter([j], [yi], s=90, color=st["color"], edgecolor="white", lw=2, zorder=3)
        moved = joint[n].get("free_vs_joint_nm", 0)
        if moved > 100:
            ax2.text(max(f, j) + 0.03, yi, f"moved {moved / 1000:.1f} µm", va="center", fontsize=10, color=INK_2)
    ax2.set_yticks(y, [f"{ts(n)}  ·  {joint[n]['reliability']}" for n in names], fontsize=10.5)
    ax2.set_xlabel("3D match score (NCC, band-passed)")
    ax2.set_xlim(0, 0.72)
    ax2.grid(axis="x", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=INK_2, ms=8, label="first pass (free)"),
                        Line2D([], [], marker="o", ls="", color=INK_2, ms=9, label="joint fit (colour = reliability)")],
               loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False, fontsize=10.5)
    ax2.set_title("Match before and after the joint fit", loc="left", fontsize=13, color=INK, pad=8)

    sp = json.loads((Path(args.joint).parent / "shared_parameters.json").read_text())
    fig.text(0.125, 0.955, f"Shared parameters (from {len(sp['used'])} confident fits): in-plane rotation "
             f"{sp['angle']:.2f}° ± {sp['angle_sd']:.2f}°, relative scale {sp['rel_scale']:.3f} ± "
             f"{sp['rel_scale_sd']:.3f}   ·   background: medium-mag slab z {args.slab[0]}–{args.slab[1]} "
             f"with the aligned tomograms pasted in", fontsize=10.5, color=INK_2)
    fig.savefig(args.out, dpi=130, bbox_inches="tight", facecolor="white")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

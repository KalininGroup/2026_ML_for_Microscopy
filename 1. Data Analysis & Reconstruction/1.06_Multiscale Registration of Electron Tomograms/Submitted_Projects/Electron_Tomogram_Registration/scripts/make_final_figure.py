"""Final summary figure (fused-evidence method).

A  where each high-mag tomogram sits in the medium-mag tomogram, coloured by reliability
B  how far each position moves between reconstructions (raw / deconv vs IsoNet), in nm
C  all three magnifications: medium-mag footprint in the low-mag tomogram, high-mag footprints
   chained through both transforms

Example:
    python scripts/make_final_figure.py --medium medium.mrc \
        --fused results/joint_final_isonet --raw results/joint_final_raw \
        --deconv results/joint_final_deconv --low-medium results/free_medium_to_low \
        --out results/final_summary_figure.png
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from hackathon_alignment.align import corner_distance

STATUS = {  # reliability is a state: colour always paired with line style + text label
    "reliable": dict(color="#0aac23", ls="-", text="reliable"),
    "uncertain": dict(color="#fbb315", ls="--", text="uncertain (position clear, lower precision)"),
    "unreliable": dict(color="#dc3c3d", ls=":", text="unreliable (candidate only)"),
}
SERIES = {"raw": dict(color="#257de0", marker="o"), "deconv": dict(color="#f47230", marker="D")}
INK, INK_2, GRID, AXIS = "#0b0b0b", "#5c5c5c", "#e7e7e7", "#c2c2c2"
HIGH_SHAPE = (68, 552, 552)


def ts(name: str) -> str:
    return re.search(r"ts_(\d+)", name).group(1)


def outline_xy(M: np.ndarray, shape) -> np.ndarray:
    """(x, y) polygon of a volume's mid-z rectangle mapped by M (into the target's voxels)."""
    z = (shape[0] - 1) / 2
    ny, nx = shape[1] - 1, shape[2] - 1
    pts = np.array([[z, 0, 0, 1], [z, 0, nx, 1], [z, ny, nx, 1], [z, ny, 0, 1], [z, 0, 0, 1]], float)
    return (pts @ M.T)[:, [2, 1]]


def load(folder: str) -> dict:
    return {ts(k): v for k, v in json.loads((Path(folder) / "results.json").read_text()).items()}


def scale_bar(ax, length_px, label, W, H, pe):
    ax.plot([W * 0.95 - length_px, W * 0.95], [H * 0.95, H * 0.95], color="white", lw=5,
            path_effects=[pe.withStroke(linewidth=8, foreground=INK)])
    ax.text(W * 0.95 - length_px / 2, H * 0.93, label, ha="center", va="bottom", color="white", fontsize=11,
            fontweight="bold", path_effects=[pe.withStroke(linewidth=3, foreground=INK)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--medium", required=True, help="medium-mag tomogram (.mrc), background of panel A")
    p.add_argument("--fused", required=True)
    p.add_argument("--raw", required=True)
    p.add_argument("--deconv", required=True)
    p.add_argument("--low-medium", required=True, help="folder with results.json of the medium -> low fit")
    p.add_argument("--low-shape", type=int, nargs=3, default=(982, 1004, 1004))
    p.add_argument("--slab", type=int, nargs=2, default=(8, 28))
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import mrcfile
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.ndimage import gaussian_filter

    fused, raw, dec = load(args.fused), load(args.raw), load(args.deconv)
    sp = json.loads((Path(args.fused) / "shared_parameters.json").read_text())
    lm = next(iter(json.loads((Path(args.low_medium) / "results.json").read_text()).values()))
    M_lm = np.asarray(lm["matrix"])

    with mrcfile.mmap(args.medium, permissive=True) as m:
        med_shape = m.data.shape
        bg = np.asarray(m.data[args.slab[0]:args.slab[1]], np.float32).mean(0)
        v_med_nm = float(m.voxel_size.x) / 10
    bg = bg - gaussian_filter(bg, 40)
    lo, hi = np.percentile(bg, [1, 99])
    v_low_nm = float(lm["low_voxel_size_nm"])  # 14 nm (140 A)

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[1, 1.1], wspace=0.28, hspace=0.3)
    axA, axB, axC = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    names = sorted(fused)

    # ---- A: high-mag footprints in the medium-mag tomogram
    axA.imshow(bg, cmap="gray", vmin=lo, vmax=hi, interpolation="lanczos")
    for t in names:
        st = STATUS[fused[t]["reliability"]]
        xy = outline_xy(np.asarray(fused[t]["matrix"]), HIGH_SHAPE)
        axA.plot(xy[:, 0], xy[:, 1], color="white", lw=4.5, solid_capstyle="round")
        axA.plot(xy[:, 0], xy[:, 1], color=st["color"], lw=2.2, ls=st["ls"])
        cx, cy = xy[:4].mean(0)
        axA.text(cx, cy, t, ha="center", va="center", fontsize=11, fontweight="bold", color=INK,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    H, W = bg.shape
    scale_bar(axA, 1000 / v_med_nm, "1 µm", W, H, pe)
    axA.set_xticks([])
    axA.set_yticks([])
    counts = {k: sum(r["reliability"] == k for r in fused.values()) for k in STATUS}
    axA.legend(handles=[Line2D([], [], color=s["color"], ls=s["ls"], lw=2.5, label=f"{s['text']}  ({counts[k]})")
                        for k, s in STATUS.items()],
               loc="upper left", bbox_to_anchor=(0, -0.01), frameon=False, fontsize=11)
    axA.set_title("A   High-mag tomograms (11 Å) in the medium-mag tomogram (40 Å)", loc="left", fontsize=13,
                  color=INK, pad=8)

    # ---- B: agreement between reconstructions
    y = np.arange(len(names))[::-1]
    axB.axvspan(0.1, v_med_nm, color="#f3f3f3", zorder=0)
    for kind, res in (("raw", raw), ("deconv", dec)):
        d = [corner_distance(np.asarray(fused[t]["matrix"]), np.asarray(res[t]["matrix"]), HIGH_SHAPE) * v_med_nm
             for t in names]
        s = SERIES[kind]
        axB.scatter(d, y + (0.15 if kind == "raw" else -0.15), s=48, color=s["color"], marker=s["marker"],
                    edgecolor="white", lw=1.5, zorder=3, label=f"{kind} vs IsoNet")
    axB.set_xscale("log")
    axB.set_xlim(0.3, 200)
    axB.set_yticks(y, [f"{t}  ·  {fused[t]['reliability']}" for t in names], fontsize=10)
    axB.set_xlabel("position difference between reconstructions (nm, log scale; worst box corner)")
    axB.grid(axis="x", color=GRID, lw=0.8)
    axB.set_axisbelow(True)
    for s_ in ("top", "right", "left"):
        axB.spines[s_].set_visible(False)
    axB.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch

    h, _ = axB.get_legend_handles_labels()
    axB.legend(handles=[*h, Patch(fc="#f3f3f3", ec="none", label=f"≤ 1 medium-mag voxel ({v_med_nm:.0f} nm)")],
               loc="lower right", frameon=False, fontsize=10)
    axB.set_title("B   Same position from raw and deconvolved reconstructions?", loc="left", fontsize=13,
                  color=INK, pad=8)

    # ---- C: all three magnifications in the low-mag frame
    Lh, Lw = args.low_shape[1], args.low_shape[2]
    axC.add_patch(plt.Rectangle((0, 0), Lw, Lh, fc="#f3f3f3", ec=AXIS, lw=1))
    mxy = outline_xy(M_lm, med_shape)
    axC.fill(mxy[:, 0], mxy[:, 1], fc="#e1e1e1", ec=INK_2, lw=1.5)
    axC.text(mxy[:4, 0].mean(), mxy[:, 1].min() - 12, "medium-mag tomogram (40 Å)", ha="center", va="bottom",
             fontsize=10, color=INK_2)
    for t in names:
        st = STATUS[fused[t]["reliability"]]
        xy = outline_xy(M_lm @ np.asarray(fused[t]["matrix"]), HIGH_SHAPE)
        axC.plot(xy[:, 0], xy[:, 1], color=st["color"], lw=1.6, ls=st["ls"] if st["ls"] != "--" else (0, (3, 1.5)))
    # zoom on the medium footprint; a small inset keeps the whole low-mag field in view
    cx, cy = mxy[:, 0].mean(), mxy[:, 1].mean()
    half = 0.8 * max(np.ptp(mxy[:, 0]), np.ptp(mxy[:, 1]))
    axC.set_xlim(cx - half, cx + half)
    axC.set_ylim(cy + half, cy - half)
    axC.set_aspect("equal")
    axC.set_xticks([])
    axC.set_yticks([])
    for s_ in axC.spines.values():
        s_.set_visible(False)
    bar = 1000 / v_low_nm
    x1, yb = cx + half * 0.92, cy + half * 0.9
    axC.plot([x1 - bar, x1], [yb, yb], color=INK, lw=3)
    axC.text(x1 - bar / 2, yb - half * 0.03, "1 µm", ha="center", va="bottom", fontsize=10, color=INK)
    ins = axC.inset_axes([0.0, 0.0, 0.26, 0.26])
    ins.add_patch(plt.Rectangle((0, 0), Lw, Lh, fc="#f3f3f3", ec=AXIS, lw=1))
    ins.fill(mxy[:, 0], mxy[:, 1], fc="#e1e1e1", ec=INK_2, lw=1)
    ins.add_patch(plt.Rectangle((cx - half, cy - half), 2 * half, 2 * half, fill=False, ec=INK, lw=0.8, ls=":"))
    ins.set_xlim(-5, Lw + 5)
    ins.set_ylim(Lh + 5, -5)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    for s_ in ins.spines.values():
        s_.set_visible(False)
    ins.text(Lw / 2, Lh + 8, f"full low-mag field ({Lw * v_low_nm / 1000:.0f} µm)", ha="center", va="top",
             fontsize=8.5, color=INK_2)
    axC.set_title("C   All three magnifications in the low-mag tomogram (140 Å)", loc="left", fontsize=13,
                  color=INK, pad=8)
    axC.text(0.0, -0.06, f"medium → low: rotation {lm['in_plane_angle_deg']:.1f}°, scale ×{lm['relative_scale']:.3f}, "
             f"NCC {lm['ncc']:.2f}, restart spread {lm['stability_median_nm']:.1f} nm",
             transform=axC.transAxes, fontsize=10, color=INK_2, va="top")

    fig.text(0.125, 0.965, f"High → medium: shared rotation {sp['angle']:.2f}° ± {sp['angle_sd']:.2f}°, relative scale "
             f"{sp['rel_scale']:.3f} ± {sp['rel_scale_sd']:.3f} (from {len(sp['used'])} confident fits); positions from fused "
             f"intensity + membrane + MIND evidence, refined in 3D on patch NCC + NGF", fontsize=10.5, color=INK_2)
    fig.savefig(args.out, dpi=120, bbox_inches="tight", facecolor="white")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

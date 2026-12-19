"""3D figures for the key documentation (docs/figures/kd/):

  placement3d.png   the 14 high-mag boxes in the medium volume, in 3D and from the side
  orthoslices.png   top / front / side cuts through one high-mag tomogram and the medium tomogram
                    resampled onto the same grid

Usage: python scripts/make_3d_figures.py [--results results/joint_final_isonet]
       [--high-dir ../data/isonet/data/high_isonet] [--tomo ts_003]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from scipy.ndimage import gaussian_filter

K = Path("docs/figures/kd")
INK, INK2 = "#1F2A36", "#5c5c5c"
COL = {"reliable": "#0aac23", "uncertain": "#fbb315", "unreliable": "#dc3c3d"}
LS = {"reliable": "-", "uncertain": "--", "unreliable": ":"}
HIGH_SHAPE = (68, 552, 552)
MED_SHAPE = (150, 1122, 1122)
SPECIMEN_Z = 50
# box faces as corner indices (corners ordered by bits z, y, x)
FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]


def corners(M):
    """Medium-voxel (z, y, x) positions of the 8 corners of a high-mag box."""
    M = np.asarray(M)
    out = []
    for i in range(8):
        p = np.array([(HIGH_SHAPE[0] - 1) * (i >> 2 & 1), (HIGH_SHAPE[1] - 1) * (i >> 1 & 1),
                      (HIGH_SHAPE[2] - 1) * (i & 1), 1.0])
        out.append((M @ p)[:3])
    return np.array(out)


def load(results):
    res = json.loads((results / "results.json").read_text())
    lab = {r["name"]: r["reliability"] for r in csv.DictReader(open(results / "summary.csv"))}
    rows = []
    for name, r in sorted(res.items()):
        short = name.split("_ts_")[1][:3]
        rows.append(dict(name=name, short="ts_" + short, label=lab.get(name, r.get("reliability")),
                         C=corners(r["matrix"])))
    return rows


def placement3d(rows, out):
    fig = plt.figure(figsize=(15, 6.4), dpi=170)
    ax = fig.add_axes([0.0, 0.02, 0.5, 0.92], projection="3d")
    # medium specimen slab as a wire box; plotting coordinates are (x, y, z) in µm
    um = 0.004
    zs = (0, SPECIMEN_Z)
    slab = np.array([[x, y, z] for z in zs for y in (0, MED_SHAPE[1]) for x in (0, MED_SHAPE[2])]) * um
    ax.add_collection3d(Line3DCollection([[slab[a], slab[b]] for a, b in EDGES], colors="#9aa5b1", lw=0.8))
    ax.add_collection3d(Poly3DCollection([[slab[i] for i in (0, 1, 3, 2)]], facecolor="#dfe5ec", alpha=0.35,
                                         edgecolor="none"))
    for r in rows:
        P = r["C"][:, ::-1] * um  # zyx -> xyz
        c = COL[r["label"]]
        ax.add_collection3d(Poly3DCollection([[P[i] for i in f] for f in FACES], facecolor=c, alpha=0.28,
                                             edgecolor=c, lw=0.9, linestyle=LS[r["label"]]))
        top = P[[4, 5, 6, 7]].mean(0)
        ax.text(top[0], top[1], P[:, 2].max() + 0.008, r["short"][3:], fontsize=7, color=INK, ha="center",
                weight="bold", zorder=10)
    ax.set_xlim(0, MED_SHAPE[2] * um); ax.set_ylim(0, MED_SHAPE[1] * um); ax.set_zlim(min(0, min(r["C"][:, 0].min() for r in rows)) * um, SPECIMEN_Z * um)
    ax.set_box_aspect((1, 1, 0.32))
    ax.view_init(elev=24, azim=-58)
    ax.set_xlabel("x (µm)", fontsize=8, labelpad=2); ax.set_ylabel("y (µm)", fontsize=8, labelpad=2)
    ax.set_zlabel("depth (µm)", fontsize=8, labelpad=2)
    ax.tick_params(labelsize=7, pad=0)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("white"); a.pane.set_edgecolor("#e2e6ea")
    fig.text(0.02, 0.95, "3D: every high-mag tomogram as a box inside the medium specimen slab",
             fontsize=11, weight="bold", color=INK)
    fig.text(0.02, 0.915, "depth axis stretched ×3 so the tilt and depth are visible", fontsize=8.5, color=INK2)

    # side view: depth of every box along x, one row per tomogram (true scale in z, stretched rows)
    bx = fig.add_axes([0.56, 0.1, 0.42, 0.78])
    order = sorted(rows, key=lambda r: r["C"][:, 2].mean())
    zmin = min(r["C"][:, 0].min() for r in rows) * 4
    for i, r in enumerate(order):
        C = r["C"]
        zlo, zhi = C[:, 0].min(), C[:, 0].max()
        c = COL[r["label"]]
        bx.barh(i, (zhi - zlo) * 4, left=zlo * 4, height=0.62, color=c, alpha=0.35, edgecolor=c,
                linestyle=LS[r["label"]], lw=1.2)
        bx.text(zmin - 10, i, r["short"], ha="right", va="center", fontsize=7.5, color=INK)
    bx.axvspan(0, SPECIMEN_Z * 4, color="#dfe5ec", alpha=0.45, zorder=0)
    bx.text(SPECIMEN_Z * 4 - 3, len(rows) - 0.3, "medium specimen slab", ha="right", va="center",
            fontsize=7.5, color=INK2)
    bx.axvspan(zmin - 8, 0, facecolor="none", hatch="///", edgecolor="#c8ced6", lw=0, zorder=0)
    bx.text(-2, len(rows) - 0.3, "outside the\nmedium volume", ha="right", va="center", fontsize=7,
            color=INK2)
    bx.set_xlim(zmin - 8, SPECIMEN_Z * 4 + 10); bx.set_ylim(-0.7, len(rows) - 0.1)
    bx.set_yticks([]); bx.set_xlabel("depth in the medium tomogram (nm)", fontsize=8.5)
    bx.tick_params(labelsize=7.5)
    for s in ("top", "right", "left"):
        bx.spines[s].set_visible(False)
    bx.set_title("Depth range of each box (the specimen sits at depth 0–200 nm)", fontsize=10, loc="left", color=INK, weight="bold")
    handles = [Line2D([], [], color=COL[k], lw=6, alpha=0.6, label=k) for k in COL]
    bx.legend(handles=handles, loc="lower right", fontsize=7.5, frameon=False)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def norm(a, sigma):
    a = gaussian_filter(a.astype(np.float32), sigma) if sigma else a.astype(np.float32)
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


def ortho(vol, gap=6):
    """XY slice with the XZ cut below and the YZ cut on the right, at the volume centre."""
    nz, ny, nx = vol.shape
    xy, xz, yz = vol[nz // 2], vol[:, ny // 2, :], vol[:, :, nx // 2].T
    H, W = ny + gap + nz, nx + gap + nz
    canvas = np.ones((H, W))
    canvas[:ny, :nx] = xy
    canvas[ny + gap:, :nx] = xz
    canvas[:ny, nx + gap:] = yz
    return canvas


def orthoslices(results, high_dir, tomo, out):
    name = next(p.stem for p in (results / "aligned" / "low_in_high_frame").glob(f"*{tomo}*.mrc"))
    with mrcfile.open(Path(high_dir) / f"{name}.mrc", permissive=True) as m:
        high = np.asarray(m.data, dtype=np.float32)
    with mrcfile.open(results / "aligned" / "low_in_high_frame" / f"{name}.mrc", permissive=True) as m:
        med = np.asarray(m.data, dtype=np.float32)
    h, md = norm(high, 2.0), norm(med, 0)
    nz, ny, nx = high.shape
    yy, xx = np.mgrid[:ny, :nx]
    cb = ((yy // 92 + xx // 92) % 2).astype(bool)
    zz = np.arange(nz)[:, None, None]
    cb3 = np.broadcast_to(cb, high.shape) ^ ((zz // 34) % 2).astype(bool)
    mix = np.where(cb3, h, md)
    panels = [(h, "High mag (11 Å)", "the tomogram being placed"),
              (md, "Medium mag on the same grid", "resampled with the fitted 3D transform"),
              (mix, "Checkerboard of the two", "structures should run straight across tiles")]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.6), dpi=170)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.04, wspace=0.05)
    for ax, (v, t, s) in zip(axs, panels):
        ax.imshow(ortho(v), cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0, -40, t, fontsize=10.5, weight="bold", color=INK)
        ax.text(0, -12, s, fontsize=8.5, color=INK2)
        ax.text(ny / 2, ny + 6 + nz / 2, "front cut (x–z)", color="white", fontsize=7.5, ha="center",
                va="center", bbox=dict(fc="#1F2A36", ec="none", alpha=0.6, pad=1.5))
        ax.text(nx + 6 + nz / 2, ny / 2, "side cut (y–z)", color="white", fontsize=7.5, ha="center",
                va="center", rotation=90, bbox=dict(fc="#1F2A36", ec="none", alpha=0.6, pad=1.5))
        ax.text(10, 22, "top cut (x–y)", color="white", fontsize=7.5,
                bbox=dict(fc="#1F2A36", ec="none", alpha=0.6, pad=1.5))
    fig.text(0.01, 0.95, f"Three cuts through {tomo} after 3D alignment: top view and two side views "
             f"(0.6 × 0.6 × 0.075 µm, true scale)", fontsize=11, weight="bold", color=INK)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/joint_final_isonet")
    ap.add_argument("--high-dir", default="../data/isonet/data/high_isonet")
    ap.add_argument("--tomo", default="ts_003")
    a = ap.parse_args()
    K.mkdir(parents=True, exist_ok=True)
    res = Path(a.results)
    placement3d(load(res), K / "placement3d.png")
    orthoslices(res, a.high_dir, a.tomo, K / "orthoslices.png")
    print("wrote", K / "placement3d.png", K / "orthoslices.png")


if __name__ == "__main__":
    main()

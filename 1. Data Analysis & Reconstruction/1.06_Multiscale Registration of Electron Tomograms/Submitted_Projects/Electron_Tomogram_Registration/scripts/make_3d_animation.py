"""Animations of the 3D result (docs/figures/kd/anim/):

  rotate3d.{mp4,gif}      the medium specimen slab (its real top-down image as the floor) with the 14
                          high-mag boxes inside, turning slowly
  depth_sweep.{mp4,gif}   a sweep down through the depth of one placement: the medium tomogram with the
                          high-mag tomogram pasted in by the fitted 3D transform, slice by slice

Usage: python scripts/make_3d_animation.py [--results results/joint_final_isonet]
       [--medium ../data/isonet/data/medium_isonet/<file>.mrc] [--high-dir ../data/isonet/data/high_isonet]
       [--tomo ts_003]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates, zoom

sys.path.insert(0, str(Path(__file__).parent))
from make_3d_figures import COL, EDGES, FACES, HIGH_SHAPE, INK, INK2, LS, MED_SHAPE, SPECIMEN_Z, load  # noqa: E402

OUT = Path("docs/figures/kd/anim")
MEDIUM = "../data/isonet/data/medium_isonet/G04_L15_ts_014_40__00Apx_corrected_iter30.mrc"


def frame_of(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def write(frames, stem, fps):
    h, w = (frames[0].shape[0] // 2) * 2, (frames[0].shape[1] // 2) * 2
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-movflags", "+faststart", str(OUT / f"{stem}.mp4")]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f[:h, :w]).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg failed")
    small = [f[::2, ::2] for f in frames[::2]]
    imageio.mimsave(OUT / f"{stem}.gif", small, duration=2 / fps, loop=0)
    print("wrote", OUT / f"{stem}.mp4", OUT / f"{stem}.gif", len(frames), "frames")


def norm(a, lo_hi=None):
    lo, hi = lo_hi if lo_hi is not None else np.percentile(a, [1, 99])
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


# ------------------------------------------------------------------------------------------ rotation
def rotate3d(rows, medium, n=144, fps=24):
    um = 0.004
    with mrcfile.mmap(medium, permissive=True) as m:
        proj = np.asarray(m.data[:SPECIMEN_Z], dtype=np.float32).mean(0)
    proj = gaussian_filter(proj, 3) - gaussian_filter(proj, 40)
    step = 8
    floor = norm(proj[::step, ::step])
    ny, nx = floor.shape
    X, Y = np.meshgrid(np.arange(nx + 1) * step * um, np.arange(ny + 1) * step * um)
    zfloor = min(0, min(r["C"][:, 0].min() for r in rows)) * um
    Z = np.zeros_like(X) + zfloor
    face = plt.cm.gray(0.25 + 0.6 * floor)

    fig = plt.figure(figsize=(9.6, 5.6), dpi=110)
    frames = []
    for i in range(n):
        fig.clf()
        ax = fig.add_axes([-0.06, -0.12, 1.12, 1.18], projection="3d", computed_zorder=False)
        ax.plot_surface(X, Y, Z, facecolors=face, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False,
                        zorder=0)
        slab = np.array([[x, y, z] for z in (0, SPECIMEN_Z) for y in (0, MED_SHAPE[1]) for x in (0, MED_SHAPE[2])]) * um
        ax.add_collection3d(Line3DCollection([[slab[a], slab[b]] for a, b in EDGES], colors="#7d8894", lw=0.8, zorder=1))
        for r in rows:
            P = r["C"][:, ::-1] * um
            c = COL[r["label"]]
            ax.add_collection3d(Poly3DCollection([[P[k] for k in f] for f in FACES], facecolor=c, alpha=0.45,
                                                 edgecolor=c, lw=1.0, linestyle=LS[r["label"]], zorder=5))
            top = P[[4, 5, 6, 7]].mean(0)
            ax.text(top[0], top[1], P[:, 2].max() + 0.01, r["short"][3:], fontsize=7, color=INK, ha="center",
                    weight="bold", zorder=20)
        ax.set_xlim(0, MED_SHAPE[2] * um); ax.set_ylim(0, MED_SHAPE[1] * um)
        ax.set_zlim(min(0, min(r["C"][:, 0].min() for r in rows)) * um, SPECIMEN_Z * um)
        ax.set_box_aspect((1, 1, 0.3))
        t = i / n
        ax.view_init(elev=26 + 12 * np.sin(2 * np.pi * t), azim=-60 + 360 * t)
        ax.set_axis_off()
        fig.text(0.02, 0.95, "3D result: the 14 high-mag tomograms inside the medium tomogram", fontsize=12,
                 weight="bold", color=INK)
        fig.text(0.02, 0.91, "floor = the real medium image (4.5 µm across); box height = 75 nm; depth stretched ×3",
                 fontsize=8.5, color=INK2)
        fig.legend(handles=[Line2D([], [], color=COL[k], lw=7, alpha=0.7, label=f"{k}") for k in COL],
                   loc="lower left", fontsize=8.5, frameon=False, bbox_to_anchor=(0.01, 0.02))
        frames.append(frame_of(fig))
    plt.close(fig)
    write(frames, "rotate3d", fps)


# ------------------------------------------------------------------------------------------ depth sweep
def depth_sweep(rows, results, medium, high_dir, tomo, fps=12, s=2.6, pad=70):
    r = next(r for r in rows if r["short"] == tomo)
    import json

    M = np.asarray(json.loads((results / "results.json").read_text())[r["name"]]["matrix"])
    Minv = np.linalg.inv(M)
    C = r["C"]
    y0, y1 = int(C[:, 1].min()) - pad, int(np.ceil(C[:, 1].max())) + pad
    x0, x1 = int(C[:, 2].min()) - pad, int(np.ceil(C[:, 2].max())) + pad
    zlo, zhi = C[:, 0].min(), C[:, 0].max()
    with mrcfile.mmap(medium, permissive=True) as m:
        med = np.asarray(m.data[:SPECIMEN_Z + 2, y0:y1, x0:x1], dtype=np.float32)
    with mrcfile.open(Path(high_dir) / f"{r['name']}.mrc", permissive=True) as m:
        high = gaussian_filter(np.asarray(m.data, dtype=np.float32), 1.2)
    med_rng = np.percentile(med[: SPECIMEN_Z], [1, 99])
    high_rng = np.percentile(high, [1, 99])
    H, W = int((y1 - y0) * s), int((x1 - x0) * s)
    yy, xx = np.mgrid[:H, :W]
    my, mx = y0 + yy / s, x0 + xx / s

    zs = np.concatenate([np.arange(max(zlo, 0) - 4, zhi + 4, 0.5)])
    zs = np.concatenate([zs, zs[::-1]])
    fig = plt.figure(figsize=(10.4, 6.6), dpi=100)
    frames = []
    for z in zs:
        mslice = map_coordinates(med, [np.full(yy.shape, z), yy / s, xx / s], order=1, mode="nearest")
        img = norm(mslice, med_rng)
        pts = np.stack([np.full(yy.shape, z), my, mx, np.ones(yy.shape)]).reshape(4, -1)
        p = (Minv @ pts)[:3].reshape(3, H, W)
        inside = np.all([(p[k] >= 0) & (p[k] <= HIGH_SHAPE[k] - 1) for k in range(3)], axis=0)
        if inside.any():
            hv = map_coordinates(high, p, order=1, mode="nearest")
            img = np.where(inside, norm(hv, high_rng), img)
        rgb = np.dstack([img] * 3)
        edge = binary_dilation(inside, iterations=3) & ~inside
        rgb[edge] = (0.96, 0.45, 0.19)

        fig.clf()
        ax = fig.add_axes([0.01, 0.03, 0.66, 0.84])
        ax.imshow(rgb, interpolation="lanczos")
        ax.set_axis_off()
        nm = z * 4
        state = "inside the high-mag tomogram" if inside.any() else "outside the high-mag tomogram (medium only)"
        fig.text(0.015, 0.95, f"Depth sweep through {tomo}: medium tomogram with the high-mag tomogram pasted in",
                 fontsize=12, weight="bold", color=INK)
        fig.text(0.015, 0.905, f"depth {nm:5.0f} nm   ·   {state}", fontsize=10, color=INK2, family="monospace")
        # side gauge: where this slice is in the slab, and the depth the box covers
        g = fig.add_axes([0.73, 0.1, 0.24, 0.74])
        g.axhspan(0, SPECIMEN_Z * 4, color="#dfe5ec")
        g.axhspan(zlo * 4, zhi * 4, xmin=0.25, xmax=0.75, color="#f6c9ad", ec="#f47230", lw=1.5)
        g.axhline(nm, color="#1F2A36", lw=2)
        g.text(0.5, zhi * 4 + 6, "high-mag box", ha="center", fontsize=8.5, color="#f47230",
               transform=g.get_yaxis_transform())
        g.text(0.98, SPECIMEN_Z * 4 - 8, "medium specimen", ha="right", fontsize=8.5, color=INK2,
               transform=g.get_yaxis_transform())
        g.set_ylim(SPECIMEN_Z * 4 + 10, min(zlo * 4, 0) - 10)
        g.set_xticks([]); g.set_ylabel("depth (nm)", fontsize=9); g.tick_params(labelsize=8)
        for sp in ("top", "right"):
            g.spines[sp].set_visible(False)
        g.set_title("current slice", fontsize=9.5, color=INK, loc="left")
        frames.append(frame_of(fig))
    plt.close(fig)
    write(frames, "depth_sweep", fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/joint_final_isonet")
    ap.add_argument("--medium", default=MEDIUM)
    ap.add_argument("--high-dir", default="../data/isonet/data/high_isonet")
    ap.add_argument("--tomo", default="ts_003")
    ap.add_argument("--only", choices=["rotate", "sweep"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = Path(a.results)
    rows = load(res)
    if a.only != "sweep":
        rotate3d(rows, a.medium)
    if a.only != "rotate":
        depth_sweep(rows, res, a.medium, a.high_dir, a.tomo)


if __name__ == "__main__":
    main()

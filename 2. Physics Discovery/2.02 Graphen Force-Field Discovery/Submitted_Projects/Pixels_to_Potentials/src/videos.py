"""Short videos for the presentation (MP4, H.264, via ffmpeg).

  movie_tracked.mp4    the raw HAADF movie with three-coordinated Si and their Si-C bonds marked
  averaging.mp4        one noisy Si patch vs the running average of all Si patches: the ring of
                       C neighbours appears at the Si-C distance, outside the C-C circle
  bulge_3d.mp4         MACE-relaxed Si in graphene, rotating, heights coloured
  si_vibration.mp4     the main in-plane Si vibration mode from the MACE Hessian (si_phonons.py)

Usage: python videos.py <data_dir> <out_dir> [which ...]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

SCALE = 0.157
ORANGE, BLUE, GREEN = "#E8743B", "#3B82C4", "#4CAF7A"


def encode(frame_dir, out, fps):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frame_dir / "f%04d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    str(out)], check=True)


def movie_tracked(data_dir, out_dir):
    img = np.load(data_dir / "3DStack13-1-exp.npy")[..., 0]
    raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    lo, hi = np.percentile(img, [1, 99.7])
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fig, ax = plt.subplots(figsize=(6.0, 6.4), dpi=150)
        for t, k in enumerate(sorted(raw)):
            f = raw[k]; rc = f[:, :2]; cls = f[:, 2].astype(int)
            tree = cKDTree(rc * SCALE); pairs = tree.query_pairs(1.95, output_type="ndarray")
            coord = np.bincount(pairs.ravel(), minlength=len(rc))
            ax.clear(); ax.imshow(img[t], cmap="gray", vmin=lo, vmax=hi); ax.axis("off")
            si3 = (cls == 1) & (coord == 3)
            for a, b in pairs:
                if si3[a] or si3[b]:
                    ax.plot(rc[[a, b], 1], rc[[a, b], 0], color=ORANGE, lw=1.2)
            ax.scatter(rc[si3, 1], rc[si3, 0], s=40, facecolors="none", edgecolors=ORANGE, lw=1.2)
            other = (cls == 1) & ~si3
            ax.scatter(rc[other, 1], rc[other, 0], s=40, facecolors="none", edgecolors=BLUE, lw=1.0)
            ax.set_title(f"HAADF-STEM movie, frame {t + 1}/50   (8 nm field of view)\n"
                         "orange: Si with 3 bonds (used)   blue: Si at edges / other", fontsize=9)
            fig.savefig(td / f"f{t:04d}.png");
        plt.close(fig)
        encode(td, out_dir / "videos" / "movie_tracked.mp4", fps=5)


def aligned_si_patches(data_dir, half=24):
    """Patches around three-coordinated Si, rotated so that one Si-C bond points along +x."""
    from scipy.ndimage import rotate
    img = np.load(data_dir / "3DStack13-1-exp.npy")[..., 0]
    raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    out = []
    big = int(half * 1.5)
    for t, k in enumerate(sorted(raw)):
        f = raw[k]; rc = f[:, :2]; cls = f[:, 2].astype(int)
        tree = cKDTree(rc * SCALE); pairs = tree.query_pairs(1.95, output_type="ndarray")
        coord = np.bincount(pairs.ravel(), minlength=len(rc))
        for i in np.where((cls == 1) & (coord == 3))[0]:
            r0, c0 = np.round(rc[i]).astype(int)
            if min(r0, c0) < big or max(r0, c0) >= 512 - big:
                continue
            nb = [b for a, b in pairs if a == i] + [a for a, b in pairs if b == i]
            v = rc[nb[0]] - rc[i]
            ang = np.degrees(np.arctan2(v[0], v[1]))           # row (down) vs column
            patch = img[t, r0 - big:r0 + big + 1, c0 - big:c0 + big + 1].astype(float)
            rot = rotate(patch, ang, reshape=False, order=1, mode="nearest")
            out.append(rot[big - half:big + half + 1, big - half:big + half + 1])
    return np.array(out)


def averaging(data_dir, out_dir):
    HALF = 24
    Xr = aligned_si_patches(data_dir, HALF)
    order = np.random.default_rng(0).permutation(len(Xr))
    steps = sorted(set(np.round(np.logspace(0, np.log10(len(Xr)), 70)).astype(int)))
    cum = np.cumsum(Xr[order], axis=0)
    final = cum[-1] / len(Xr)
    vmin, vmax = np.percentile(final, 1), np.percentile(final, 97)   # let the Si saturate so C shows
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fig, ax = plt.subplots(1, 2, figsize=(8, 4.3), dpi=150)
        frames = steps + [steps[-1]] * 20
        for n_i, n in enumerate(frames):
            for a in ax:
                a.clear(); a.axis("off")
            one = Xr[order[(n - 1) % len(Xr)]]
            ax[0].imshow(one, cmap="gray", vmin=np.percentile(one, 1), vmax=np.percentile(one, 99.5))
            ax[0].set_title("one Si, one frame", fontsize=10)
            avg = cum[n - 1] / n
            ax[1].imshow(avg, cmap="gray", vmin=vmin, vmax=vmax)
            ax[1].set_title(f"average of {n} Si (rotated to line up a bond)", fontsize=10)
            for r, c in ((1.42, BLUE), (1.56, ORANGE)):
                ax[1].add_patch(plt.Circle((HALF, HALF), r / SCALE, fill=False, color=c, lw=1.2, ls="--"))
            ax[1].text(1, 47, "blue: C–C distance 1.42 Å   orange: measured Si–C 1.56 Å", color="w", fontsize=7)
            fig.suptitle("Averaging beats noise: the three C neighbours of Si appear", fontsize=11)
            fig.savefig(td / f"f{n_i:04d}.png")
        plt.close(fig)
        encode(td, out_dir / "videos" / "averaging.mp4", fps=8)


def bulge_3d(out_dir):
    from ase.io import read
    at = read(out_dir / "results" / "mace_si_graphene_relaxed.xyz")
    p = at.positions.copy(); cell = np.diag(at.cell)
    i = at.get_chemical_symbols().index("Si")
    d = p - p[i]; d[:, :2] -= cell[:2] * np.round(d[:, :2] / cell[:2])
    keep = np.linalg.norm(d[:, :2], axis=1) < 8.5
    d = d[keep]; si = np.array(at.get_chemical_symbols())[keep] == "Si"
    far = np.linalg.norm(d[:, :2], axis=1) > 7
    d[:, 2] -= d[far, 2].mean()
    tree = cKDTree(d); bonds = tree.query_pairs(2.0, output_type="ndarray")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fig = plt.figure(figsize=(6.4, 5.4), dpi=150); ax = fig.add_subplot(projection="3d")
        fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9)
        for n, az in enumerate(np.linspace(0, 360, 120, endpoint=False)):
            ax.clear()
            for a, b in bonds:
                ax.plot(*d[[a, b]].T, color="0.6", lw=0.6)
            sc = ax.scatter(*d[~si].T, c=d[~si, 2], cmap="viridis", vmin=0, vmax=1.9, s=28)
            ax.scatter(*d[si].T, color=ORANGE, s=200)
            ax.set_xlim(-8, 8); ax.set_ylim(-8, 8); ax.set_zlim(-0.3, 2.2)
            ax.set_box_aspect((1, 1, 0.45), zoom=1.45); ax.view_init(elev=22, azim=az); ax.set_axis_off()
            ax.set_title("MACE-MP-0: substitutional Si (orange) sits 1.8 Å above the sheet\n"
                         "its neighbours are lifted ~1 Å: a local bulge (colour = height; height drawn ×3)", fontsize=9)
            fig.savefig(td / f"f{n:04d}.png")
        plt.close(fig)
        encode(td, out_dir / "videos" / "bulge_3d.mp4", fps=24)


def si_vibration(out_dir):
    from ase.io import read
    h = np.load(out_dir / "results" / "si_hessian.npz"); H, dyn = h["H"], h["dyn"]
    at = read(out_dir / "results" / "mace_si_graphene_relaxed.xyz")
    m = np.repeat(at.get_masses()[dyn], 3)
    w2, vec = np.linalg.eigh(H / np.sqrt(np.outer(m, m)))
    i_si = at.get_chemical_symbols().index("Si"); a = int(np.where(dyn == i_si)[0][0])
    wt = vec[3 * a] ** 2 + vec[3 * a + 1] ** 2
    mode = int(np.argmax(wt))                                   # mode with most Si in-plane motion
    u = (vec[:, mode] / np.sqrt(m)).reshape(-1, 3); u /= np.abs(u).max()
    p = at.positions; cell = np.diag(at.cell)
    d = p - p[i_si]; d[:, :2] -= cell[:2] * np.round(d[:, :2] / cell[:2])
    keep = np.linalg.norm(d[:, :2], axis=1) < 6.5
    idx = np.where(keep)[0]; disp = np.zeros((len(p), 3)); disp[dyn] = u
    tree = cKDTree(d[idx]); bonds = tree.query_pairs(2.0, output_type="ndarray")
    si_mask = idx == i_si
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fig, ax = plt.subplots(figsize=(5.4, 5.4), dpi=150)
        for n, ph in enumerate(np.linspace(0, 4 * np.pi, 96, endpoint=False)):
            q = d[idx, :2] + 0.35 * np.sin(ph) * disp[idx, :2]
            ax.clear(); ax.set_aspect("equal"); ax.axis("off")
            for a_, b_ in bonds:
                ax.plot(*q[[a_, b_]].T, color="0.6", lw=1)
            ax.scatter(*q[~si_mask].T, s=60, color="0.3"); ax.scatter(*q[si_mask].T, s=160, color=ORANGE)
            ax.set_xlim(-6.5, 6.5); ax.set_ylim(-6.5, 6.5)
            ax.set_title("Main in-plane Si vibration (MACE, amplitude exaggerated)\n"
                         "~52 meV after calibration; measured by vibrational EELS: ~55 meV", fontsize=9)
            fig.savefig(td / f"f{n:04d}.png")
        plt.close(fig)
        encode(td, out_dir / "videos" / "si_vibration.mp4", fps=24)


def main(data_dir, out_dir, which):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    (out_dir / "videos").mkdir(exist_ok=True)
    jobs = {"movie": lambda: movie_tracked(data_dir, out_dir), "averaging": lambda: averaging(data_dir, out_dir),
            "bulge": lambda: bulge_3d(out_dir), "vibration": lambda: si_vibration(out_dir)}
    for w in which or jobs:
        jobs[w](); print("done", w, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])

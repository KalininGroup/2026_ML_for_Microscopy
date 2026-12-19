"""Full-movie digital twin built from our Si-C force law.

For every real frame:
  - atom layout from the provided labels (where atoms and holes are),
  - the three C neighbours of each lattice Si moved radially so the projected
    Si-C length equals our law's prediction (r_eq 1.77 A, the pre-17-Dec headline; the bias
    test does not depend on the exact value; Si 0.85 A above its
    neighbours -> 1.553 A),
  - atoms drawn with the measured single-atom brightness and width
    (validated against abTEM, src/abtem_check.py),
  - noise with the gain measured from the real images at lattice intensities,
  - regions more than 2.2 A from any labelled atom (holes, contamination)
    copied from the real frame, so the twin differs from reality only where
    our model applies.

Outputs a twin data folder (same file layout as data/, so every analysis script
runs on it unchanged), and videos/twin_side_by_side.mp4.

Usage: python src/twin_movie.py <data_dir> <out_dir> <twin_data_dir>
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
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

SCALE = 0.157
AMP = {0: 0.055, 1: 0.23}
SIG = {0: 1.877, 1: 2.385}
BG = 0.079
L1_LAW = float(np.sqrt(1.77 ** 2 - 0.85 ** 2))
STAMP = 9


def noise_gain(img, frames=range(0, 50, 5)):
    """var/mean of the image at lattice intensities (0.07-0.10), low-gradient pixels."""
    M, V = [], []
    for t in frames:
        im = img[t].astype(float); mu = gaussian_filter(im, 1.5); r = im - mu; g = np.hypot(*np.gradient(mu))
        sel = (g < np.percentile(g, 30)) & (mu > 0.07) & (mu < 0.10)
        M.append(mu[sel]); V.append(r[sel] ** 2)
    M, V = np.concatenate(M), np.concatenate(V)
    return float(V.mean() / M.mean())


def law_positions(f):
    rc = f[:, :2].copy(); cls = f[:, 2].astype(int); xy = rc * SCALE
    pairs = cKDTree(xy).query_pairs(1.95, output_type="ndarray")
    coord = np.bincount(pairs.ravel(), minlength=len(xy))
    nb = [[] for _ in xy]
    for a, b in pairs:
        nb[a].append(b); nb[b].append(a)
    moved = 0
    for i in np.where((cls == 1) & (coord == 3))[0]:
        if any(cls[j] == 1 for j in nb[i]):
            continue
        for j in nb[i]:
            v = f[j, :2] - f[i, :2]
            rc[j] = f[i, :2] + v / np.linalg.norm(v) * L1_LAW / SCALE
        moved += 1
    return rc, cls, moved


def render(shape, rc, cls):
    img = np.full(shape, BG)
    ys = np.arange(-STAMP, STAMP + 1)
    for (r, c), k in zip(rc, cls):
        r0, c0 = int(round(r)), int(round(c))
        if r0 < -STAMP or c0 < -STAMP or r0 > shape[0] + STAMP or c0 > shape[1] + STAMP:
            continue
        rr = r0 + ys; cc = c0 + ys
        okr = (rr >= 0) & (rr < shape[0]); okc = (cc >= 0) & (cc < shape[1])
        g = AMP[k] * np.exp(-((rr[okr, None] - r) ** 2 + (cc[None, okc] - c) ** 2) / (2 * SIG[k] ** 2))
        img[np.ix_(rr[okr], cc[okc])] += g
    return img


def main(data_dir, out_dir, twin_dir):
    rng = np.random.default_rng(0)
    raw_img = np.load(data_dir / "3DStack13-1-exp.npy")
    raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    img = raw_img[..., 0]; keys = sorted(raw)
    gain = noise_gain(img)
    twin = np.empty_like(img, dtype=np.float32); n_moved = 0
    for t, k in enumerate(keys):
        rc, cls, moved = law_positions(raw[k]); n_moved += moved
        model = render(img.shape[1:], rc, cls)
        noisy = rng.poisson(np.clip(model, 0, None) / gain) * gain
        lab = np.zeros(img.shape[1:], bool)
        ij = np.round(raw[k][:, :2]).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < img.shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < img.shape[2])
        lab[ij[ok, 0], ij[ok, 1]] = True
        dist = distance_transform_edt(~lab) * SCALE
        w = np.clip((2.6 - dist) / 0.8, 0, 1)                   # 1 inside the lattice, 0 beyond 2.6 A
        twin[t] = w * noisy + (1 - w) * img[t]
    twin_dir.mkdir(parents=True, exist_ok=True)
    out = raw_img.copy().astype(np.float32); out[..., 0] = twin
    np.save(twin_dir / "3DStack13-1-exp.npy", out)
    np.save(twin_dir / "3DStack13-1-coord.npy", raw, allow_pickle=True)
    res = dict(L1_law_A=L1_LAW, noise_gain=gain, si_sites_moved_per_frame=n_moved / len(keys),
               amp=AMP, sigma_px=SIG, background=BG)
    (out_dir / "results" / "twin_movie.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    # side-by-side video, 4 nm crop around the region with most lattice Si
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); W = 256; r0, c0 = 128, 128
        for t in range(len(keys)):
            fig, axs = plt.subplots(1, 2, figsize=(10, 5.3), dpi=110)
            for ax, im, title in ((axs[0], img[t], "real microscope"), (axs[1], twin[t], "digital twin (our force law)")):
                crop = im[r0:r0 + W, c0:c0 + W]
                ax.imshow(crop, cmap="gray", vmin=0.02, vmax=0.35); ax.axis("off"); ax.set_title(title, fontsize=12)
            fig.suptitle(f"frame {t + 1}/50 · lattice drawn from physics, holes and contamination copied from the real frame",
                         fontsize=9)
            fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.88, wspace=0.03)
            fig.savefig(td / f"f{t:04d}.png"); plt.close(fig)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "5", "-i", str(td / "f%04d.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(out_dir / "videos" / "twin_side_by_side.mp4")], check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))

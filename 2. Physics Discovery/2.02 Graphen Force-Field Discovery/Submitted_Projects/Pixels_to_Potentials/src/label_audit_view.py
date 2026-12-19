"""Picture of the label audit (Step 14): where the provided labels miss atoms.

For every Si with only two labelled neighbours, the empty third site is
checked in the smoothed image. Sites as bright as a labelled C atom are ringed
in red (probably a missed atom); sites that look like vacuum are ringed in white
(a real hole edge). Shows the frame with the most flagged sites, cropped around
them, raw image on the left and labels on the right.

Usage: python src/label_audit_view.py <data_dir> <out_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

SCALE = 0.157
ORANGE, CYAN, RED = "#E07B39", "#4FC3F7", "#FF3B3B"


def audit_frame(img, f, c_p5):
    rc = f[:, :2]; cls = f[:, 2].astype(int)
    im = gaussian_filter(img.astype(float), 1.0)
    pairs = cKDTree(rc * SCALE).query_pairs(1.95, output_type="ndarray")
    nb = [[] for _ in rc]
    for a, b in pairs:
        nb[a].append(b); nb[b].append(a)
    missed, edge = [], []
    for i in np.where(cls == 1)[0]:
        if len(nb[i]) != 2:
            continue
        v = (rc[nb[i][0]] - rc[i]) + (rc[nb[i][1]] - rc[i]); p = rc[i] - v / np.linalg.norm(v) * 1.56 / SCALE
        if not (5 < p[0] < img.shape[0] - 5 and 5 < p[1] < img.shape[1] - 5):
            continue
        val = map_coordinates(im, p[:, None], order=1)[0]
        if val > c_p5:
            missed.append(p)
        elif val < 0.05:
            edge.append(p)
    return np.array(missed).reshape(-1, 2), np.array(edge).reshape(-1, 2)


def main(data_dir, out_dir):
    img = np.load(data_dir / "3DStack13-1-exp.npy")[..., 0]
    raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    keys = sorted(raw)
    # C brightness threshold (5th percentile of labelled C), as in src/si_vae.py
    vals = []
    for t, k in enumerate(keys[:10]):
        f = raw[k]; c = f[f[:, 2] == 0][:200, :2]
        vals += list(map_coordinates(gaussian_filter(img[t].astype(float), 1.0), c.T, order=1))
    c_p5 = np.percentile(vals, 5)
    best = max(range(len(keys)), key=lambda t: len(audit_frame(img[t], raw[keys[t]], c_p5)[0]))
    f = raw[keys[best]]; missed, edge = audit_frame(img[best], f, c_p5)
    # crop 5 nm box around the densest group of flagged sites
    W = int(50 / SCALE)
    centre = missed[np.argmax([np.sum(np.linalg.norm(missed - m, axis=1) < W / 2) for m in missed])]
    r0 = int(np.clip(centre[0] - W / 2, 0, img.shape[1] - W)); c0 = int(np.clip(centre[1] - W / 2, 0, img.shape[2] - W))
    crop = img[best, r0:r0 + W, c0:c0 + W]
    sel = lambda p: (p[:, 0] >= r0) & (p[:, 0] < r0 + W) & (p[:, 1] >= c0) & (p[:, 1] < c0 + W)
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.8))
    for ax in axs:
        ax.imshow(crop, cmap="gray", vmax=np.percentile(crop, 99.5)); ax.axis("off")
    axs[0].set_title(f"raw image, frame {best} (5 × 5 nm)", fontsize=11)
    ax = axs[1]
    C = f[f[:, 2] == 0, :2]; S = f[f[:, 2] == 1, :2]
    for P, col, s in ((C, CYAN, 6), (S, ORANGE, 26)):
        m = sel(P); ax.scatter(P[m, 1] - c0, P[m, 0] - r0, s=s, color=col, lw=0)
    for P, col, lab in ((missed, RED, "empty site that looks like a C atom"), (edge, "white", "empty site that looks like vacuum")):
        m = sel(P)
        ax.scatter(P[m, 1] - c0, P[m, 0] - r0, s=160, facecolors="none", edgecolors=col, lw=1.8, label=f"{lab} ({m.sum()})")
    ax.scatter([], [], s=6, color=CYAN, label="provided C label"); ax.scatter([], [], s=26, color=ORANGE, label="provided Si label")
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(W - 0.5, -0.5)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.85)
    ax.set_title("provided labels; red rings: atom probably missed by the labels\n(empty third site next to a Si that is as bright as a C atom)", fontsize=11)
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig13_label_audit_view.png", dpi=150); plt.close(fig)
    print("frame", best, "flagged", len(missed), "vacuum-like", len(edge))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

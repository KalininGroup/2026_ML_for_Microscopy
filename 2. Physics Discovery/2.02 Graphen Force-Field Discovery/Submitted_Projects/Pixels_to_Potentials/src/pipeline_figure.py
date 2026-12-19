"""Pipeline diagram (v2): five stages, each shown with a real thumbnail from the project,
a validation band underneath, and the textbook route that fails.

Output: figures/fig18_pipeline_v2.png
Usage: python src/pipeline_figure.py <data_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

INK, MUTE, ORANGE, CYAN, BLUE, GREEN, RED = "#14191d", "#5b6670", "#E07B39", "#4FC3F7", "#3B6FB6", "#3A9A5B", "#C8443A"


def thumbs(data_dir, out_dir):
    img = np.load(data_dir / "3DStack13-1-exp.npy")[0, ..., 0]
    coords = np.load(out_dir / "results" / "atom_finder_coords_v2.npy", allow_pickle=True)[()]
    f = coords[sorted(coords)[0]]
    si = f[f[:, 2] == 1]
    # crop around a Si with neighbours, away from the border
    h = 40
    ok = si[(si[:, 0] > h + 2) & (si[:, 0] < 510 - h) & (si[:, 1] > h + 2) & (si[:, 1] < 510 - h)]
    # cleanest surroundings: lowest mean brightness spread (no contamination or hole)
    score = [img[int(r) - h:int(r) + h, int(q) - h:int(q) + h].std() for r, q, _ in ok]
    c = ok[int(np.argmin(score)), :2].astype(int)
    crop = img[c[0] - h:c[0] + h, c[1] - h:c[1] + h]
    sel = (np.abs(f[:, 0] - c[0]) < h) & (np.abs(f[:, 1] - c[1]) < h)
    pts = f[sel].copy(); pts[:, :2] -= c - h
    ll = np.load(out_dir / "results" / "loss_landscape.npz")
    L = open(out_dir / "results" / "mace_si_graphene_relaxed.xyz").read().split("\n"); n = int(L[0])
    a = [l.split() for l in L[2:2 + n]]
    xyz = np.array([[float(v) for v in x[1:4]] for x in a]); el = np.array([x[0] for x in a])
    i = int(np.where(el == "Si")[0][0]); xyz -= xyz[i]
    m = (np.abs(xyz[:, 0]) < 7) & (np.abs(xyz[:, 1]) < 1.5)
    return crop, pts, ll, xyz[m], el[m]


def main(data_dir, out_dir):
    crop, pts, ll, xyz, el = thumbs(data_dir, out_dir)
    ev = json.loads((out_dir / "results" / "evidence.json").read_text())
    bz = json.loads((out_dir / "results" / "boltzmann_compare.json").read_text())
    fig = plt.figure(figsize=(18, 7.6)); fig.patch.set_facecolor("white")
    W, X0, GAP, Y0, H = 0.168, 0.025, 0.031, 0.40, 0.46
    stages = [("1  Movie", "50 noisy HAADF-STEM frames\nof Si atoms in graphene"),
              ("2  Find atoms (ML)", "own U-Net, trained only on\nsimulated images"),
              ("3  Measure the bond (ML)", "differentiable image model\nfitted by gradient descent"),
              ("4  Add physics", "MACE-MP-0: Si height 0.85 Å\nand stiffness 32 eV/Å²"),
              ("5  Force law", "U = ½·32·(r − 1.80 Å)²\nfrom four measurements")]
    boxes = []
    for k, (t, s) in enumerate(stages):
        x = X0 + k * (W + GAP)
        fig.patches.append(FancyBboxPatch((x, Y0), W, H, boxstyle="round,pad=0.004,rounding_size=0.012",
                                          transform=fig.transFigure, fc="#f3f6f8", ec="none", zorder=-5))
        fig.text(x + 0.012, Y0 + H - 0.04, t, fontsize=14, weight="bold", color=INK)
        fig.text(x + 0.012, Y0 + 0.025, s, fontsize=10.5, color=MUTE, va="bottom", linespacing=1.3)
        boxes.append(fig.add_axes([x + 0.03, Y0 + 0.14, W - 0.06, H - 0.22]))
        if k < 4:
            fig.patches.append(matplotlib.patches.FancyArrowPatch((x + W + 0.004, Y0 + H / 2), (x + W + GAP - 0.004, Y0 + H / 2),
                               transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22, color=INK, lw=2))
    from scipy.ndimage import gaussian_filter
    sm = gaussian_filter(crop.astype(float), 1.0)
    ax = boxes[0]; ax.imshow(sm, cmap="gray", vmin=np.percentile(sm, 5), vmax=np.percentile(sm, 99.7)); ax.axis("off")
    ax = boxes[1]; ax.imshow(sm, cmap="gray", alpha=0.55, vmin=np.percentile(sm, 5), vmax=np.percentile(sm, 99.7))
    ax.scatter(pts[pts[:, 2] == 0, 1], pts[pts[:, 2] == 0, 0], s=14, color=CYAN, lw=0)
    ax.scatter(pts[pts[:, 2] == 1, 1], pts[pts[:, 2] == 1, 0], s=60, color=ORANGE, lw=0); ax.axis("off")
    ax = boxes[2]; Z = np.sqrt(ll["Z"]); ax.contourf(ll["L1s"], ll["p2s"], Z, 18, cmap="Blues_r")
    p = ll["path"]; ax.plot(p[:, 0], p[:, 1], color=ORANGE, lw=2); ax.plot(p[-1, 0], p[-1, 1], "o", color=ORANGE, ms=7)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("Si–C length →", fontsize=9, color=MUTE)
    ax = boxes[3]
    for e, col, s in (("C", CYAN, 70), ("Si", ORANGE, 220)):
        q = xyz[el == e]; ax.scatter(q[:, 0], 3 * q[:, 2], s=s, color=col, lw=0, zorder=3)
    nb = np.argsort(np.linalg.norm(xyz, axis=1))[1:4]
    for j in nb:
        ax.plot([0, xyz[j, 0]], [0, 3 * xyz[j, 2]], color=ORANGE, lw=2, zorder=2)
    ax.set_xlim(-7, 7); ax.set_ylim(-6.6, 1.2); ax.axis("off")
    zn = 3 * xyz[nb[0], 2]
    ax.annotate("", xy=(3.2, 0.0), xytext=(3.2, zn), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2))
    ax.text(3.6, zn / 2, "0.85 Å", fontsize=10, va="center", color=INK)
    ax.text(0, -6.5, "side view, heights ×3", fontsize=8.5, color=MUTE, ha="center")
    ax = boxes[4]; r = np.linspace(1.6, 2.0, 100)
    ax.plot(r, 0.5 * 32 * (r - 1.80) ** 2, color=ORANGE, lw=3)
    lo, hi = ev["r_eq_consensus_A"][0] - ev["r_eq_consensus_A"][1], ev["r_eq_consensus_A"][0] + ev["r_eq_consensus_A"][1]
    ax.axvspan(lo, hi, color=ORANGE, alpha=0.15, lw=0)
    ax.set_xlabel("Si–C bond length r (Å)", fontsize=9, color=MUTE); ax.set_ylabel("energy (eV)", fontsize=9, color=MUTE)
    ax.tick_params(labelsize=8, colors=MUTE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # validation band
    vy, vh = 0.15, 0.15
    x0, x1 = X0 + (W + GAP), X0 + 4 * (W + GAP) + W
    fig.patches.append(FancyBboxPatch((x0, vy), x1 - x0, vh, boxstyle="round,pad=0.004,rounding_size=0.012",
                                      transform=fig.transFigure, fc="none", ec=GREEN, lw=2, ls=(0, (5, 3))))
    fig.text(x0 + 0.012, vy + vh - 0.04, "Checked at every step", fontsize=13, weight="bold", color=GREEN)
    checks = ["Digital twin of the whole movie:\neach method's own bias measured", "abTEM electron-scattering\nsimulation of the images",
              "Bulk SiC and diamond stiffness\nvs experiment: +3%, +4%", "Si vibration vs vibrational\nEELS: −5%",
              "Literature found with\nValency MCP Bond"]
    for k, t in enumerate(checks):
        fig.text(x0 + 0.012 + k * (x1 - x0 - 0.02) / 5, vy + 0.025, t, fontsize=10, color=INK, linespacing=1.3)
    # failed textbook route
    fy = 0.035
    fig.text(X0, fy + 0.03, "✗  Textbook route: bond-length histogram → Boltzmann inversion", fontsize=11.5, weight="bold", color=RED)
    fig.text(X0, fy, f"A movie with frozen atoms gives the same C–C 'spring' (κ {bz['twin']['C-C']['kappa_per_A2']:.0f} vs "
             f"{bz['real']['C-C']['kappa_per_A2']:.0f} Å⁻²): it measures image noise, and comes out {bz['C-C_true_k_over_boltzmann_k']:.0f}× too soft.",
             fontsize=10.5, color=MUTE)
    fig.text(X0, 0.93, "From pixels to a force law: Si–C bond in graphene", fontsize=18, weight="bold", color=INK)
    fig.savefig(out_dir / "figures" / "fig18_pipeline_v2.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

"""result.png: where the program places the edges, on images saved by check.py (outputs/3.3, specimen 405). No server needed.

The edges are found again here with the functions of metro.py; the pixel size comes from the saved frames.csv."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c3_02_sem_defect_hunt"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from metro import clean, dark_band, disc_edge, folded, lattice_period, profile, rims, wall_band
from semlib.measure import fit_circle
from semlib.pillars import rim, top_profile, wall

OUT = Path(__file__).resolve().parents[2] / "outputs/3.3"
EDGE = "#f2a600"
SEED = 405


def load(group, name, k=-1):
    """The k-th saved image of that name in the last run of the group that has frames.csv, and its pixel [m]."""
    run = sorted((d for d in OUT.glob(f"*/{group}_{SEED}_1_*") if (d / "frames.csv").exists()), key=lambda d: d.stat().st_mtime)[-1]
    n, _, px = [r for r in csv.reader(open(run / "frames.csv")) if r[1] == name][k]
    return np.load(run / f"{int(n):03d}_{name}.npy").astype(np.float32) / 65535, float(px)


def show(ax, im, px, title):
    ax.imshow(im, cmap="gray", vmin=np.percentile(im, .5), vmax=np.percentile(im, 99.7))
    field = 1024 * px * 1e6
    b = max(b for b in (.05, .1, .2, .5, 1, 2, 5, 10, 20, 50, 100) if b < field / 4)
    n = b * 1e-6 / px
    ax.add_patch(plt.Rectangle((20, 668), n + 30, 84, color="black", alpha=.65, lw=0, zorder=4))
    ax.plot([35, 35 + n], [738, 738], color="white", lw=4, solid_capstyle="butt", zorder=5)
    ax.text(35, 718, f"{b:g} µm" if b >= 1 else f"{b * 1000:.0f} nm", color="white", fontsize=11, zorder=5)
    ax.set_title(title, fontsize=11, color="#191919"), ax.axis("off"), ax.autoscale(False)


def lines(ax, rows, across):
    for r in np.ravel(rows):
        (ax.axhline if across else ax.axvline)(r, color=EDGE, lw=1.3)


def periodic(ax, group, name, axis, title):
    im, px = load(group, name)
    P = profile(im, axis)
    T, w = folded(P)
    g = np.gradient(ndi.gaussian_filter1d(P, 1.0))
    # all the rising edges together: the start that collects the largest slope over all periods
    u0 = max(np.arange(8, 8 + T, .25), key=lambda u: np.interp(np.arange(u, len(g) - 8, T), np.arange(len(g)), g).mean())
    up = np.arange(u0, len(g), T)
    show(ax, im, px, title.format(w=w * px * 1e9, d=w / T))
    lines(ax, [[u, u + w] for u in up], bool(axis))


fig, axes = plt.subplots(3, 3, figsize=(12, 10.2), layout="constrained")
A = iter(axes.flat)

ax = next(A)
im, px = load("mems", "close")
q = rims(np.median(clean(im), 1), 5.01e-6 / px)
show(ax, im, px, f"MEMS fingers\nwidth {np.mean(q[:, 1] - q[:, 0]) * px * 1e6:.2f}, narrow gap {(q[1, 0] - q[0, 1]) * px * 1e6:.2f} µm")
lines(ax, q, True)
periodic(next(A), "um-asic-m1-width", "tracks", 1, "Chip, M1 tracks\nwidth {w:.0f} nm")
periodic(next(A), "um-asic-m4-width", "tracks", 0, "Chip, M4 tracks\nwidth {w:.0f} nm")

ax = next(A)
im, px = load("um-lens-diameter", "lens")
u, v, R, _ = disc_edge(im, 512, 384, .465 * 768)
show(ax, im, px, f"Metalens\ndiameter {2 * R * px * 1e6:.1f} µm")
ax.add_patch(plt.Circle((u, v), R, fill=False, color=EDGE, lw=1.5))

ax = next(A)
im, px = load("um-lens-period", "lattice")
T = lattice_period(clean(im))
show(ax, im, px, f"Test grid of the lens\nrow spacing {T * px * 1e9:.1f} nm (distance between the lines)")
lines(ax, [384 - T / 2, 384 + T / 2], True)

ax = next(A)
im, px = load("um-lens-pillar-diameter", "pillar")
c = clean(im)
t, b, _ = wall(c, 384., 512., 330)
x, y = top_profile(c, 384., 512., 330)
e = rim(x * px, y) / px
# centre of the pillar: circle through the crest of the bright rim
v, u = np.nonzero(ndi.gaussian_filter(c, 2) > .75 * ndi.gaussian_filter(c, 2).max())
u0, v0, *_ = fit_circle(u.astype(float), v.astype(float))
show(ax, im, px, f"Pillar from above\ntop diameter {2 * (t + e) * px * 1e9:.0f} nm (dashed: inner rise, {2 * t * px * 1e9:.0f} nm)")
for q, s in ((t + e, "-"), (t, "--")):
    ax.add_patch(plt.Circle((u0, v0), q, fill=False, color=EDGE, lw=1.5, ls=s))

periodic(next(A), "grating", "teeth", 0, "Photonic grating\ntooth width / pitch {d:.3f}")

ax = next(A)
im, px = load("um-tilt-height", "tilt")
q = wall_band(im, 383.5 - 14.07e-6 * np.sin(.5) / 2 / px, px)
show(ax, im, px, f"Finger side wall, sample tilted\nheight {(q[1] - q[0]) * px / np.sin(.5) * 1e6:.2f} µm after correction for tilt")
lines(ax, q, True)

ax = next(A)
im, px = load("um-pic-cladding", "wall_block")
q = dark_band(im, px, 110, .7e-6)
show(ax, im, px, "Low wall of the cladding task, tilted\nthe ripple hides the edges: least reliable task")
lines(ax, q, True)
fig.savefig(Path(__file__).with_name("result.png"), dpi=100)

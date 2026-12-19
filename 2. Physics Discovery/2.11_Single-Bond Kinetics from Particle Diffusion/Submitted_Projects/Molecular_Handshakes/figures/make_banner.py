"""README banner in the style of the pitch title slide: labelled example tracks (colour = bond number)
behind a phage gripping LPS on a membrane.
    python -I figures/make_banner.py        -> figures/banner.png
"""
from pathlib import Path
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyBboxPatch
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[1]; OUT = Path(__file__).resolve().parent
PUB = Path(os.environ.get("BONDKIN_DATA", ROOT / "data/public"))  # organiser data (Zenodo 24957323)
BG, FG, DIM = "#0b0d12", "#f2f2f2", "#8a8f98"
CYAN, MAG, GOLD = "#4dd0e1", "#ff5ca8", "#ffd166"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "figure.facecolor": BG, "savefig.facecolor": BG})
NMAX = 6
BOND = ListedColormap([plt.cm.viridis(v) for v in [0.98, 0.82, 0.64, 0.48, 0.34, 0.22]])
bc = lambda n: BOND((np.asarray(n) - 1) / (NMAX - 1) * 0.999)

# helpers copied from make_final.py (pitch)
def canvas(fig, rect, xl, yl):
    ax = fig.add_axes(rect); ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal"); ax.set_axis_off(); return ax

def phage(ax, x, y, s=1.0, spikes=6, grip=None, glow=True):
    """P22-like podophage: icosahedral head, short tail, six tailspikes."""
    ang = np.radians(np.arange(6) * 60 + 30); R = 1.0 * s
    hx, hy = x + R * np.cos(ang), y + 1.9 * s + R * np.sin(ang)
    if glow:
        for r, a in [(1.5, 0.05), (1.3, 0.08)]:
            ax.add_patch(Circle((x, y + 1.9 * s), r * s, fc=CYAN, ec="none", alpha=a, zorder=1))
    ax.add_patch(Polygon(np.c_[hx, hy], closed=True, fc="#13232b", ec=CYAN, lw=2.2, zorder=3))
    for i in range(6):   # icosahedral facets
        ax.plot([x, hx[i]], [y + 1.9 * s, hy[i]], color=CYAN, lw=0.9, alpha=0.6, zorder=4)
    t = np.linspace(0, 4 * np.pi, 120)   # packed DNA hint
    ax.plot(x + 0.45 * s * np.cos(t) * np.linspace(1, 0.2, 120), y + 1.9 * s + 0.45 * s * np.sin(t) * np.linspace(1, 0.2, 120), color=MAG, lw=1, alpha=0.8, zorder=4)
    ax.add_patch(FancyBboxPatch((x - 0.18 * s, y + 0.45 * s), 0.36 * s, 0.5 * s, boxstyle="round,pad=0.02", fc="#13232b", ec=CYAN, lw=1.8, zorder=3))
    ax.plot([x, x], [y + 0.45 * s, y + 0.05 * s], color=CYAN, lw=2.5, zorder=3)   # tail needle
    feet = []
    for i, a in enumerate(np.linspace(-70, 70, spikes)):
        r = np.radians(a); L = 1.25 * s
        x1, y1 = x + 0.25 * s * np.sin(r), y + 0.6 * s
        x2, y2 = x + L * np.sin(r), y + 0.6 * s - 0.6 * L * np.cos(r) - 0.15 * s
        on = grip is not None and i < grip
        ax.plot([x1, x2], [y1, y2], color=GOLD if on else "#c9a227", lw=4 if on else 3, solid_capstyle="round", zorder=2)
        feet.append((x2, y2, on))
    return feet

def membrane(ax, x0, x1, y):
    ax.add_patch(FancyBboxPatch((x0, y - 0.35), x1 - x0, 0.35, boxstyle="round,pad=0.02", fc="#1b2a3a", ec="none"))
    for xi in np.arange(x0 + 0.1, x1, 0.22):
        ax.add_patch(Circle((xi, y - 0.05), 0.07, fc="#3d5a80", ec="none"))

def lps(ax, x, y_top, y_bot, hot=False):
    yy = np.linspace(y_bot, y_top, 30); xx = x + 0.08 * np.sin(yy * 9)
    ax.plot(xx, yy, color=MAG if hot else "#7a6a8a", lw=2 if hot else 1.3, alpha=1 if hot else 0.7)


W, H = 12.0, 3.4
d = pd.read_parquet(PUB / "examples_bonds/tracks/8PXAOX.parquet").sort_values(["track_id", "frame"])
fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 100); bg.set_ylim(0, 100 * H / W); bg.set_axis_off()
win = d[(d.frame > 1960) & (d.frame <= 2000)]
for _, g in win.groupby("track_id"):
    if len(g) > 1:
        p = np.c_[g.x_um, g.y_um * H / W]; seg = np.stack([p[:-1], p[1:]], 1)
        bg.add_collection(LineCollection(seg, colors=bc(g.bonds.values[1:]), linewidths=1.0, alpha=0.35))
ax = canvas(fig, [0.70, 0.06, 0.26, 0.88], (-3, 3), (-1.5, 4))
membrane(ax, -3, 3, -0.6)
for x2, y2, on in phage(ax, 0, 0.2, 1.0, grip=4):
    if on: lps(ax, x2, y2, -0.6, hot=True)
fig.text(0.045, 0.82, "Counting molecular handshakes\nwith a camera", fontsize=27, weight="bold", va="top", linespacing=1.1)
fig.text(0.045, 0.36, "Single-bond kinetics of phages from Brownian motion", fontsize=16, color=CYAN, va="top")
fig.text(0.045, 0.19, "Challenge 2.11 · ML for Microscopy Hackathon 2026 · simulated benchmark", fontsize=11.5,
         color=DIM, va="top")
fig.savefig(OUT / "banner.png", dpi=150)
print("wrote", OUT / "banner.png")

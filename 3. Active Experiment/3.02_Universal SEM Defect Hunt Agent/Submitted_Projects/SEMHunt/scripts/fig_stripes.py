"""Figure for the stripe finding of challenge 3.3 (HANDOFF 9.44): the same wall on the public page and on the server,
and the lead trench whose two parallel faces carry the stripes shifted by their height difference.

    python scripts/fig_stripes.py            # writes submission/3.3/fig_stripes.png and .pdf

Frames: sandbox sessions on the server and the public page, Dec 16, 2026 (seed 11601: window wall of the MEMS
specimen at 45 degrees, 20 000 x, backscatter; seed 12002: trench at 20 degrees, 12 000 x, in-lens, device layer
2.9 um)."""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "submission", "3.3")
D = np.load(os.path.join(HERE, "data", "stripes.npz"))
Q, SROT = 1.0 / 16.0, math.radians(2.0)
INK, DIM, A, B = "#191919", "#666666", "#257de0", "#f47230"          # the write-ups' blue and orange
DARK_HALO = [pe.withStroke(linewidth=1.8, foreground="black")]
_ARIAL = "/System/Library/Fonts/Supplemental/"
if os.path.exists(_ARIAL + "Arial.ttf"):
    for _f in ("Arial.ttf", "Arial Bold.ttf"):
        if os.path.exists(_ARIAL + _f):
            font_manager.fontManager.addfont(_ARIAL + _f)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"]})
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.6, "text.color": INK, "pdf.fonttype": 42})


def show(ax, img, pix_um, bar_um, title):
    lo, hi = np.percentile(img, [0.5, 99.7])
    ax.imshow(np.clip((img - lo) / (hi - lo), 0, 1), cmap="gray", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(DIM); s.set_linewidth(0.6)
    h, w = img.shape
    n = bar_um / pix_um
    ax.plot([0.06 * w, 0.06 * w + n], [0.92 * h, 0.92 * h], color="white", lw=2.0, solid_capstyle="butt", path_effects=DARK_HALO, zorder=20)
    ax.text(0.06 * w + n / 2, 0.885 * h, f"{bar_um * 1000:g} nm" if bar_um < 1 else f"{bar_um:g} µm", color="white", fontsize=7.5,
            ha="center", va="bottom", path_effects=DARK_HALO, zorder=20)
    letter, _, rest = title.partition("  ")                              # bold panel letter, then the plain title
    ax.text(0.0, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left", color=INK)
    ax.text(0.0, 1.03, "    " + rest, transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left", color=INK)


fig = plt.figure(figsize=(10.0, 5.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.62], hspace=0.30, wspace=0.06, left=0.06, right=0.985, top=0.94, bottom=0.10)
pix20k = 127.0 / 20000 / 1024 * 1000                                   # um per pixel at 20 000 x (field 127 mm / magnification)
crop = (slice(184, 584), slice(280, 760))
show(fig.add_subplot(gs[0, 0]), D["page"][crop].astype(float), pix20k, 0.5, "a  public page: wall at 45 degrees, 20 000 x")
show(fig.add_subplot(gs[0, 1]), D["server"][crop].astype(float), pix20k, 0.5, "b  server: same seed, same settings")
tr = D["trench"].astype(float)
pix12k = 127.0 / 12000 / 1024 * 1000
show(fig.add_subplot(gs[0, 2]), tr[124:644, 200:824], pix12k, 1.0, "c  server: trench at 20 degrees, 12 000 x")

# profile across the trench: mean along the (turned) rows
h, w = tr.shape
uu = np.arange(150, 874) - w / 2
sv = np.arange(h)[:, None] - math.tan(SROT) * uu[None, :]
lo = math.floor(sv.min()); b = np.floor((sv - lo) * 4).astype(int)
n = np.bincount(b.ravel()); s = np.bincount(b.ravel(), tr[:, 150:874].ravel())
ok = np.nonzero(n > 0.97 * n.max())[0]
p = s[ok[0]:ok[-1] + 1] / n[ok[0]:ok[-1] + 1]
u = (lo + (ok[0] + np.arange(len(p)) + 0.5) / 4 - (h - 1) / 2 - 0.5) * math.cos(SROT) * pix12k
tilt, tD = math.radians(20.0), 2.9
period = Q / math.tan(tilt)
vt, vlead = -tD * math.sin(tilt), 3.0 * math.cos(tilt) - tD * math.sin(tilt)
ax = fig.add_subplot(gs[1, :])
ax.plot(u, p / 1000, color=INK, lw=0.7)
top, floor = (vt - 0.3 - 1.8, vt - 0.3), (0.15, vlead - 0.22 - 0.25 * math.sin(tilt))
ax.axvspan(*top, color=A, alpha=0.13, lw=0); ax.axvspan(*floor, color=B, alpha=0.13, lw=0)
# stripe positions: the top face's own phase, and the same train shifted by h / (Q cos tilt)
m = (u > top[0]) & (u < top[1])
z = np.sum(np.hanning(m.sum()) * (p[m] - p[m].mean()) * np.exp(-2j * np.pi * u[m] / period))
ph = np.angle(z) / (2 * np.pi)
shift = (tD / (Q * math.cos(tilt))) % 1.0
y0, y1 = ax.get_ylim()
for k in range(-40, 40):
    xa = (k - ph) * period
    if top[0] < xa < top[1]:
        ax.plot([xa, xa], [y0, y0 + 0.07 * (y1 - y0)], color=A, lw=1.0)
    xb = (k - ph + shift) * period
    if floor[0] < xb < floor[1]:
        ax.plot([xb, xb], [y0, y0 + 0.07 * (y1 - y0)], color=B, lw=1.0)
ax.set_ylim(y0, y1)
ax.text(np.mean(top), y1 - 0.06 * (y1 - y0), "top of the device layer", color=A, fontsize=8.5, ha="center", va="top")
ax.text(np.mean(floor), y1 - 0.06 * (y1 - y0), "trench floor (buried oxide)", color=B, fontsize=8.5, ha="center", va="top")
ax.text(0.5 * (vt + 0.0), y1 - 0.06 * (y1 - y0), "wall", color=DIM, fontsize=8.5, ha="center", va="top")
ax.text(vlead + 0.45, y1 - 0.06 * (y1 - y0), "lead", color=DIM, fontsize=8.5, ha="center", va="top")
ax.set_xlim(top[0] - 0.25, vlead + 0.9)
ax.set_xlabel("position across the trench in the image (um)", fontsize=9, color=INK)
ax.set_ylabel("signal (thousand counts)", fontsize=9, color=INK)
ax.tick_params(labelsize=8, colors=INK)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.set_title(f"d  profile across c: stripes {period * 1000:.0f} nm apart on both faces. Blue ticks: the stripes of the top face.\n"
             f"    Orange ticks: the same train moved by h / (Q cos 20 deg) = {tD / (Q * math.cos(tilt)):.2f} periods, for the true h = 2.9 um and Q = 1/16 um.",
             fontsize=8.5, color=INK, loc="left")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"fig_stripes.{ext}"), dpi=200)
print("phase of the top face %.3f, predicted shift %.3f" % (ph % 1, shift))

# ---- the compact row used in the two-page summary: the three frames only, with the trench labeled ---------------
fig = plt.figure(figsize=(6.5, 1.56))                                   # panels cut to 8:5 to save height on the page
gs = fig.add_gridspec(1, 3, wspace=0.05, left=0.004, right=0.996, top=0.855, bottom=0.01)
crop = (slice(284, 584), slice(280, 760))
show(fig.add_subplot(gs[0, 0]), D["page"][crop].astype(float), pix20k, 0.5, "a  public page, wall at 45 degrees")
show(fig.add_subplot(gs[0, 1]), D["server"][crop].astype(float), pix20k, 0.5, "b  server, same seed and settings")
ax = fig.add_subplot(gs[0, 2])
r0, c0 = 164, 200
show(ax, tr[r0:554, c0:824], pix12k, 1.0, "c  server, trench at 20 degrees")
cy = (h - 1) / 2 + 0.5 - r0                                             # row of the wall's foot (the frame's center)
for v0, v1, name, col in ((top[0], top[1], "top face", A), (floor[0], floor[1], "trench floor", B)):
    y0_, y1_ = cy + v0 / pix12k, cy + v1 / pix12k
    y0_, y1_ = max(y0_, 8), min(y1_, 554 - r0 - 8)
    ax.plot([600, 600], [y0_, y1_], color=col, lw=2.2, solid_capstyle="butt", path_effects=DARK_HALO)
    ax.text(586, 0.5 * (y0_ + y1_), name, color="white", fontsize=7.5, ha="right", va="center", path_effects=DARK_HALO)
ax.text(586, cy + 0.5 * vt / pix12k, "wall", color="white", fontsize=7.5, ha="right", va="center", path_effects=DARK_HALO)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"fig_stripes_row.{ext}"), dpi=300)

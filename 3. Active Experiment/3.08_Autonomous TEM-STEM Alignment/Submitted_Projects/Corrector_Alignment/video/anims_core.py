"""Shared drawing helpers for the CHEM 522 animations.

Every animation draws one frame: fn(fig, t, P, S, **kw).
P(name, dur) -> eased 0..1 progress since event `name`; S(name) -> seconds since it.
"""
import numpy as np
import matplotlib
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch, Polygon, Circle, Ellipse, Wedge

INK, AMBER, TEAL, RED = "#1B1F3B", "#E9A23B", "#1F8A84", "#C8553D"
MUTED, CARD, LIGHT, HLY, PURPLE, BLUE = "#6B7080", "#F2F4F8", "#C9D6E8", "#FFD640", "#6A4C93", "#3B6EA8"
GREEN, PINK = "#4C9A2A", "#D16BA5"
GRID = "#E6E9F0"
TA = LinearSegmentedColormap.from_list("ta", [TEAL, "#8FB9A8", AMBER])
PAL = [TEAL, AMBER, PURPLE, RED, BLUE, GREEN, PINK]

matplotlib.rcParams.update({
    "font.family": ["Calibri", "Segoe UI Symbol", "DejaVu Sans"], "mathtext.fontset": "stix",
    "font.size": 18, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.linewidth": 1.4})

__all__ = [n for n in dir() if not n.startswith("__")]


def _ease(p):
    p = min(max(p, 0.0), 1.0)
    return 1 - (1 - p) ** 3


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _plain(fig, rect=(0.02, 0.02, 0.96, 0.96), xlim=(-1, 1), ylim=(-1, 1), equal=True):
    ax = fig.add_axes(list(rect))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if equal:
        ax.set_aspect("equal")
    ax.axis("off")
    return ax


def _plot_ax(fig, rect, xlim, ylim, xlabel=None, ylabel=None, ticks=True):
    ax = fig.add_axes(list(rect))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    _clean(ax)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=20)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=20)
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    ax.tick_params(labelsize=16)
    return ax


def _arrow(ax, x0, y0, x1, y1, color=INK, lw=3, ms=24, alpha=1.0, style="-|>", z=3, ls="-"):
    if alpha <= 0.01 or np.hypot(x1 - x0, y1 - y0) < 1e-6:
        return
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 alpha=min(1.0, alpha), shrinkA=0, shrinkB=0, zorder=z, linestyle=ls))


def _curved(ax, x0, y0, x1, y1, rad=0.3, color=INK, lw=2.4, ms=20, alpha=1.0, z=3):
    if alpha <= 0.01:
        return
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 alpha=min(1.0, alpha), connectionstyle="arc3,rad=%g" % rad, zorder=z,
                                 shrinkA=0, shrinkB=0))


def _t(ax, x, y, s, a=1.0, size=22, color=INK, **kw):
    if a > 0.02:
        kw.setdefault("zorder", 6)
        ax.text(x, y, s, fontsize=size, color=color, alpha=min(1.0, a), **kw)


def _lerp(a, b, s):
    a = np.asarray(a, float)
    return a + (np.asarray(b, float) - a) * s


def _box(ax, cx, cy, w, h, fc, ec=None, a=1.0, lw=2.0, r=0.03, z=2, ls="-"):
    if a <= 0.02:
        return
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=%g" % r,
                                fc=fc, ec=ec or fc, lw=lw, alpha=min(1.0, a), zorder=z, linestyle=ls))


def _rect(ax, x, y, w, h, fc, ec=None, a=1.0, lw=1.5, z=2, hatch=None):
    if a <= 0.02:
        return
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec or fc, lw=lw, alpha=min(1.0, a), zorder=z, hatch=hatch))


def _yscale(ax):
    """Data-units of y that span the same pixels as one data-unit of x (1.0 on equal-aspect axes)."""
    if ax.get_aspect() == 1.0:
        return 1.0
    bb = ax.get_position()
    fw, fh = ax.figure.get_size_inches()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return (abs(y1 - y0) / (bb.height * fh)) / (abs(x1 - x0) / (bb.width * fw))


def _dot(ax, x, y, r, color, a=1.0, z=4, ec=None, lw=1.5):
    """A round dot of x-radius r (stays round on unequal axes)."""
    if a <= 0.02:
        return
    ax.add_patch(Ellipse((x, y), 2 * r, 2 * r * _yscale(ax), fc=color, ec=ec or color, lw=lw, alpha=min(1.0, a),
                         zorder=z))


def _ring(ax, cx, cy, rx, ry, color, a=1.0, lw=3, z=5, ls="-", fill=None, fa=0.15):
    if a <= 0.02:
        return
    if fill:
        ax.add_patch(Ellipse((cx, cy), 2 * rx, 2 * ry, fc=fill, ec="none", alpha=min(1.0, a) * fa, zorder=z - 1))
    ax.add_patch(Ellipse((cx, cy), 2 * rx, 2 * ry, fc="none", ec=color, lw=lw, alpha=min(1.0, a), zorder=z,
                         linestyle=ls))


def _check(ax, x, y, ok, a=1.0, size=30):
    _t(ax, x, y, "✓" if ok else "✗", a, size=size, color=TEAL if ok else RED, ha="center", va="center",
       fontweight="bold")


def _die(ax, cx, cy, n, s=0.4, a=1.0, fc="white", ec=INK, pip=INK, z=3):
    """A die face showing n pips, centred at (cx, cy), side s."""
    if a <= 0.02:
        return
    ys = _yscale(ax)
    _box(ax, cx, cy, s, s * ys, fc, ec=ec, a=a, lw=2.2, r=s * 0.12, z=z)
    o = s * 0.27
    spots = {1: [(0, 0)], 2: [(-1, 1), (1, -1)], 3: [(-1, 1), (0, 0), (1, -1)],
             4: [(-1, 1), (1, 1), (-1, -1), (1, -1)], 5: [(-1, 1), (1, 1), (0, 0), (-1, -1), (1, -1)],
             6: [(-1, 1), (1, 1), (-1, 0), (1, 0), (-1, -1), (1, -1)]}[n]
    for dx, dy in spots:
        _dot(ax, cx + dx * o, cy + dy * o * ys, s * 0.075, pip, a=a, z=z + 1)


def _stepper(S, name, period, n):
    """Index 0..n-1 that advances every `period` seconds after event `name` (clamped)."""
    s = S(name)
    if s < 0:
        return 0
    return int(min(n - 1, s // period))


__all__ = [n for n in dir() if not n.startswith("__")]

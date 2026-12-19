"""Colour code of the project: theory blue, pseudo-experiment red, real experiment graphite, on a light ground.
Energy on x, filling (or gate) on y."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

CMAP_THEORY = LinearSegmentedColormap.from_list("theory_blue", ["#f7fafd", "#d5e4f5", "#008ce3", "#00204d"])
CMAP_PSEUDO = LinearSegmentedColormap.from_list("pseudo_red", ["#fdf9f6", "#f6cfc4", "#db4f3d", "#7a1c12"])
CMAP_EXP = LinearSegmentedColormap.from_list("exp_graphite", ["#fafaf8", "#d9d9d4", "#6e6e6a", "#0a0a0a"])


def norm(M, pct=99.5, gamma=0.6):
    return PowerNorm(gamma, 0, np.nanpercentile(np.clip(M, 0, None), pct))


def show(ax, x, y, M, kind="theory", **kw):
    """pcolormesh of M (n_x, n_y) with x on the horizontal axis; kind in theory|pseudo|exp."""
    cmap = dict(theory=CMAP_THEORY, pseudo=CMAP_PSEUDO, exp=CMAP_EXP)[kind]
    return ax.pcolormesh(x, y, np.asarray(M).T, cmap=cmap, norm=norm(M), shading="nearest", rasterized=True, **kw)

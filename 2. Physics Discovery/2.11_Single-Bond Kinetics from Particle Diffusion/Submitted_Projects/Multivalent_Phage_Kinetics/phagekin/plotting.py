"""Shared matplotlib style: thin marks, recessive grid, text in text inks, fixed categorical order."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .config import CAT, GRID, TEXT, TEXT2


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.6, "lines.markersize": 4,
        "legend.frameon": False, "axes.prop_cycle": matplotlib.cycler(color=CAT),
    })


def k_cmap(N):
    """Sequential single-hue (blue) ramp for ordinal bond number k = 1..N (light -> dark)."""
    cm = LinearSegmentedColormap.from_list("kblue", ["#a9cdf5", "#257de0", "#0b2f5c"])
    return [cm(i / max(N - 1, 1)) for i in range(N)]

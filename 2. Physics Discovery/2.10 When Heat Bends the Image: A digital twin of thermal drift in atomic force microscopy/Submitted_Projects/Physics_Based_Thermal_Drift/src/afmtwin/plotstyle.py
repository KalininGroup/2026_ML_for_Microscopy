"""Shared matplotlib style (validated categorical palette, recessive axes)."""
import matplotlib as mpl

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
AXIS_COLORS = {"x": SERIES[0], "y": SERIES[1], "z": SERIES[2]}
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9a9a9a"


def apply():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "image.cmap": "afmhot",
    })


def shade_programme(ax, programme, color="#f4f4f4"):
    """Light background bands for the constant-temperature holds."""
    for (a, b) in programme.hold_windows:
        ax.axvspan(a / 60, b / 60, color=color, zorder=0, lw=0)

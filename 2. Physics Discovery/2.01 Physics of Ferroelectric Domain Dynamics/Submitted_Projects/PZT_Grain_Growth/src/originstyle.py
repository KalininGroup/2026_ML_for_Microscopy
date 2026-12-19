"""Style of the line charts: OriginLab-like look with Times New Roman.

Thick black frame, ticks pointing in on the bottom and left, minor ticks, no grid, frameless legend, large filled
symbols. Each series has its own colour and its own symbol, so it can be told apart in greyscale too.

    import originstyle as ls
    ls.apply(12); color=ls.SERIES[k], marker=ls.MARKERS[k]; ls.label(ax, "(a)"); ls.save(fig, path_without_extension)
"""
import matplotlib

K, R, B, G = "#000000", "#FF0000", "#0000FF", "#008000"
M, OLIVE, NAVY, PURPLE, WINE, DCYAN = "#FF00FF", "#808000", "#000080", "#800080", "#800000", "#008080"
GREY = "#808080"
SERIES = [K, R, B, G, M, OLIVE, NAVY, PURPLE, WINE, DCYAN]
MARKERS = ["s", "o", "^", "v", "D", "<", ">", "p", "h", "*"]
C1, C3 = B, R
REF = dict(color=GREY, lw=0.8, ls=":")


def apply(size=12):
    """size ~12-14 for slides, ~9 for a journal column."""
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
        "mathtext.default": "it",
        "font.size": size, "axes.labelsize": size + 1, "xtick.labelsize": size, "ytick.labelsize": size,
        "legend.fontsize": size - 1, "legend.frameon": False, "legend.handlelength": 2.2,
        "axes.linewidth": 1.5, "lines.linewidth": 1.5, "lines.markersize": 7.5, "lines.markeredgewidth": 1.2,
        "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": K, "axes.labelcolor": K,
        "axes.grid": False, "axes.titleweight": "normal",
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": False,
        "xtick.major.size": 6, "ytick.major.size": 6, "xtick.minor.size": 3, "ytick.minor.size": 3,
        "xtick.major.width": 1.5, "ytick.major.width": 1.5, "xtick.minor.width": 1.0, "ytick.minor.width": 1.0,
        "xtick.color": K, "ytick.color": K, "xtick.labelcolor": K, "ytick.labelcolor": K,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "white",
    })


def label(ax, s, x=0.04, y=0.95):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="top")


def save(fig, path_noext, dpi=200):
    fig.savefig(path_noext + ".png", dpi=dpi)

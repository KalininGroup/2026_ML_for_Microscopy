"""Shared matplotlib style: validated categorical order, single-hue sequential, diverging w/ grey mid."""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# categorical slots in fixed order (validated default palette, light surface)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_COLOR = {
    "DIC (IC-GN)": "#191919",
    "RefineNet x3": C[0], "RAFT + RefineNet": C[2], "RefineNet": C[6],
    "RAFT (pretrained)": C[1], "DIS": C[3], "Farneback": C[4],
}
# diverging (polarity: displacement, strain): blue <- grey -> orange-red
DIV = LinearSegmentedColormap.from_list("div", ["#1c5aa6", "#7fb0e6", "#e6e6e6", "#f5a07a", "#b8431b"])
# sequential (magnitude: error, uncertainty): one hue light -> dark
SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f7fd", "#9cc3f0", "#257de0", "#0d3c78"])
# confidence 0..1: low = warm warning, high = neutral (only distrust draws the eye)
CONF = LinearSegmentedColormap.from_list("conf", ["#b8431b", "#f5a07a", "#e6e6e6", "#ffffff"])


def setup():
    mpl.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
        "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6, "lines.linewidth": 2,
        "figure.dpi": 110, "savefig.bbox": "tight", "image.interpolation": "nearest",
    })

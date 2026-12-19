# -*- coding: utf-8 -*-
"""Shared visual style for the Challenge 3.10 research-brief figures.

One palette across all four figures: graphite ink, slate baseline, amber ours,
crimson for the weakest result.  Figures are drawn at their exact printed width
(7.34 in) so font sizes in points equal print sizes.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

# ---- palette ---------------------------------------------------------------
INK = "#14181D"
INK_SOFT = "#2A3038"
SLATE = "#586270"
MUTED = "#8A93A0"
RULE = "#D6DAE0"
RULE_SOFT = "#E6E9ED"
PANEL = "#F6F7F8"
PAPER = "#FFFFFF"
AMBER = "#E39A2B"
AMBER_DARK = "#9A5E0B"
AMBER_SOFT = "#FBF0DB"
AMBER_LIGHT = "#F3D29A"
CYAN = "#1B9AAA"
CYAN_DARK = "#0E6E7A"
CYAN_SOFT = "#DDF1F3"
CRIMSON = "#BB473C"
CRIMSON_SOFT = "#F7E3E0"

# series colours
C_BASE = "#8A93A0"     # official baseline
C_OURS = "#E39A2B"     # our detector
C_EARLIER = "#1B9AAA"  # our earlier detector
C_WEAK = "#BB473C"     # double tip

TOPO_CMAP = LinearSegmentedColormap.from_list(
    "ink_amber",
    ["#0C1418", "#16303A", "#1B5E6A", "#2E93A3", "#B9A56A", "#E9A63C", "#F8E3B4", "#FFFAEE"],
)

FONT = "Segoe UI"
FONT_NUM = "Bahnschrift"


def setup():
    mpl.rcParams.update({
        "font.family": FONT,
        "font.sans-serif": [FONT, "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "axes.labelcolor": INK_SOFT,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.7,
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "text.color": INK,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 2.4,
        "ytick.major.pad": 2.4,
        "legend.fontsize": 8.0,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def save(fig, stem):
    """Save the PNG at 300 dpi (exact printed size) and a PDF copy."""
    fig.savefig(FIG / f"{stem}.png", dpi=300)
    fig.savefig(FIG / f"{stem}.pdf")
    plt.close(fig)

"""Workflow diagram for the slides (English), presentation version.

Usage: python scripts/fig_flujo.py → results/figures/flujo_en.png
Five numbered steps in a row and two layers below (electronic structure and validation). Each text is measured with
the renderer and shrunk if it does not fit its box.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots  # noqa: E402

BLUE, AQUA, ORANGE = plots.S_BLUE, plots.S_AQUA, plots.S_ORANGE
INK, INK2 = plots.S_TEXT, plots.S_TEXT2


def fit_text(ax, fig, x, y, s, w_max, h_max, size, **kw):
    """Escribe el texto y reduce el tamaño hasta que quepa en w_max × h_max (unidades de datos)."""
    t = ax.text(x, y, s, fontsize=size, **kw)
    r = fig.canvas.get_renderer()
    while size > 6:
        bb = t.get_window_extent(r).transformed(ax.transData.inverted())
        if bb.width <= w_max and bb.height <= h_max:
            break
        size -= 0.5; t.set_fontsize(size)
    return t


def box(ax, fig, x, y, w, h, title, body, color, num=None):
    hb = 0.27
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=color, lw=2.2, zorder=2))
    ax.add_patch(FancyBboxPatch((x, y + h - hb), w, hb, boxstyle="round,pad=0,rounding_size=0.05", fc=color, ec=color, lw=2.2, zorder=3))
    ax.add_patch(plt.Rectangle((x, y + h - hb), w, hb / 2, fc=color, ec=color, lw=0, zorder=3))
    fit_text(ax, fig, x + w / 2, y + h - hb / 2, title, w - 0.12, hb - 0.04, 13, ha="center", va="center", color="white",
             weight="bold", zorder=4)
    fit_text(ax, fig, x + w / 2, y + (h - hb) / 2, body, w - 0.14, h - hb - 0.1, 10.5, ha="center", va="center", color=INK,
             linespacing=1.45, zorder=4)
    if num is not None:
        ax.add_patch(Circle((x + 0.01, y + h + 0.01), 0.1, fc="white", ec=color, lw=2, zorder=5))
        ax.text(x + 0.01, y + h + 0.01, str(num), ha="center", va="center", fontsize=10, weight="bold", color=color, zorder=6)


def arrow(ax, a, b, color):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, lw=1.8, color=color, shrinkA=0, shrinkB=0, zorder=1))


def main():
    plots.slide_style(11)
    plt.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=(13, 5.0))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 6.5); ax.set_ylim(0, 2.5); ax.axis("off")
    W, H, Y, G = 1.08, 1.0, 1.38, 0.22
    xs = [0.12 + i * (W + G) for i in range(5)]
    steps = [("Candidates", "skeleton from the article\n+ 10 groups at one site\n(H, CH$_3$, NH$_2$, OH, SH, …)"),
             ("Geometry", "GFN2-xTB for all\nr$^2$SCAN-3c for the\nDFT subset (gas phase)"),
             ("Simulated AFM", "ppafm, CO probe\nk 0.25–0.5 N/m\n3 amplitudes, 2 faces"),
             ("Registration", "rotation, mirror,\nshift and height,\nsame for all candidates"),
             ("Score", "ZNCC per height\nat the site, difference\nto R = H ± SD")]
    for i, (x, (t, b)) in enumerate(zip(xs, steps)):
        box(ax, fig, x, Y, W, H, t, b, BLUE, num=i + 1)
        if i < 4:
            arrow(ax, (x + W + 0.02, Y + (H - 0.27) / 2), (xs[i + 1] - 0.02, Y + (H - 0.27) / 2), BLUE)
    LW, LH, LY = 2.38, 0.92, 0.12
    box(ax, fig, xs[1], LY, LW, LH, "Electronic-structure layer",
        "ωB97X-D4/def2-TZVP density and potential\nQTAIM graphs and ∇$^2$ρ (Multiwfn)\nfull-density Pauli + DFT electrostatics in ppafm", AQUA)
    box(ax, fig, xs[3], LY, LW, LH, "Validation before use",
        "simulation vs simulation\nknown molecules (PTCDA, H$_2$Pc, TOAT), Δf(z) spectra\ncriteria written before every run", ORANGE)
    arrow(ax, (xs[1] + LW / 2, LY + LH + 0.02), (xs[2] + W / 2, Y - 0.03), AQUA)
    arrow(ax, (xs[3] + LW / 2, LY + LH + 0.02), (xs[4] + W / 2, Y - 0.03), ORANGE)
    fig.savefig(ROOT / "results/figures/flujo_en.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    print("escrita flujo_en.png")


if __name__ == "__main__":
    main()

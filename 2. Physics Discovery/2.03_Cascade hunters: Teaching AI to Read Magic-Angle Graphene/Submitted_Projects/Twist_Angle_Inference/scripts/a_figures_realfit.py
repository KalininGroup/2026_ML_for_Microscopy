"""Figures for the real-fit findings (lab log entries 29, 31, 33). Writes figures/a_*.png (git-ignored).

    python scripts/a_figures_realfit.py

  a_temperature.png   one spot, four temperatures: how well the 11.6 K theory matches (entry 29)
  a_offgrid.png       off-grid truth: where C's matcher lands, synthetic and real (entries 31, 33)

The numbers are the logged results, copied verbatim from the entries named on each figure; they are
produced by scripts/real_choi_temperature.py, scripts/a_sample_table.py and scripts/a_offgrid_synth.py
(those need C's code on PYTHONPATH, which cannot share a process with this package, hence the copy).
Palette as in a_figures.py: blue = our measurement, orange = second series, ink greys for text.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
OUT = Path("figures")
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlecolor": INK})

# entry 29 (scripts/real_choi_temperature.py)
T = np.array([2.0, 7.0, 9.5, 20.0])
R_STAR = np.array([0.285, 0.452, 0.513, 0.537])
THETA_T = ["1.06", "1.08", "1.08", "1.06"]
NOISE_CTL = {7.0: (0.4487, 0.4514), 9.5: (0.5121, 0.5128)}     # 2 K-level noise added, seeds 1-3
# entry 33 (scripts/a_offgrid_synth.py)
DELTA = np.array([0.02, 0.04, 0.08])
EDGE_TOP = np.array([0.625, 0.062, 0.729])
EDGE_BOTTOM = np.array([1.000, 0.562, 0.833])
TOP04 = {1.00: 5, 1.02: 19, 1.04: 21, 1.06: 3}                 # truth 1.10, library edge 1.06, 48 items
# entry 31 (scripts/a_sample_table.py) and entry 21 (lever arm)
EXT4B = dict(authors=1.21, spectral=1.02, lever=1.191, lever_sd=0.025)


def _save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fig_temperature():
    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.axvspan(10, 15, color=GRID, lw=0)
    ax.text(15.3, 0.595, "← THF-DMFT ordering\n    ~10-15 K (shaded)", ha="left", va="top", color=INK2, fontsize=9)
    ax.axvline(11.6, color=INK2, lw=1.5, ls=(0, (4, 3)))
    ax.text(11.75, 0.212, "theory grid: 11.6 K", color=INK2, fontsize=10, va="bottom")
    ax.plot(T, R_STAR, color=BLUE, lw=2, zorder=2)
    ax.scatter(T, R_STAR, s=90, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    for t, r, th in zip(T, R_STAR, THETA_T):
        ax.text(t, r - 0.03, f"{r:.3f}\nθ {th}°", ha="center", va="top", color=INK, fontsize=9.5)
    for t, (lo, hi) in NOISE_CTL.items():
        ax.plot([t + 0.55, t + 0.55], [lo - 0.002, hi + 0.002], color=ORANGE, lw=5, solid_capstyle="round", zorder=4)
    ax.annotate("orange, just right of each dot:\nsame map with the 2 K map's\nnoise added (3 seeds) -\nscore moves by ≤ 0.003",
                xy=(10.1, 0.509), xytext=(15.6, 0.33), color=INK2, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlim(0, 22); ax.set_ylim(0.2, 0.6)
    ax.set_xlabel("measurement temperature (K)")
    ax.set_ylabel("best match to the theory grid\n(warped correlation r*)")
    ax.set_title("One spot, four temperatures (Choi et al. 2021, Fig. 4f-i, 1.07°): the 11.6 K theory\n"
                 "matches colder data worse, while the inferred twist angle stays put. Log entry 29.",
                 loc="left", fontsize=11)
    _save(fig, "a_temperature.png")


def fig_offgrid():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.15]))
    a1.grid(axis="y", color=GRID, lw=0.8); a1.set_axisbelow(True)
    a1.axhline(0.9, color=INK2, lw=1.2, ls=(0, (4, 3)))
    a1.text(0.081, 0.915, "pre-registered bar: 0.9", ha="right", va="bottom", color=INK2, fontsize=9)
    for y, col, lab in ((EDGE_TOP, BLUE, "truth above the library"), (EDGE_BOTTOM, ORANGE, "truth below the library")):
        a1.plot(DELTA, y, color=col, lw=2)
        a1.scatter(DELTA, y, s=80, color=col, edgecolor="white", linewidth=2, zorder=3)
        a1.text(DELTA[-1] + 0.003, y[-1], lab, color=INK, va="center", fontsize=10)
    a1.text(0.04, EDGE_TOP[1] - 0.06, "6 %", ha="center", va="top", color=INK, fontsize=10)
    a1.set_xticks(DELTA, ["0.02°", "0.04°", "0.08°"]); a1.set_xlim(0.01, 0.115); a1.set_ylim(-0.08, 1.08)
    a1.set_xlabel("how far the true angle lies beyond the library edge")
    a1.set_ylabel("share of fits that stop at the edge")
    a1.set_title("Synthetic test, 48 items per point (log 33):\nthe edge does not catch off-grid samples", loc="left", fontsize=11)

    a2.grid(axis="y", color=GRID, lw=0.8); a2.set_axisbelow(True)
    xs = np.array(sorted(TOP04)); n = np.array([TOP04[x] for x in xs])
    a2.bar(xs, n, width=0.016, color=BLUE, edgecolor="white", linewidth=2)
    for x, c in zip(xs, n):
        a2.text(x, c + 0.6, str(c), ha="center", va="bottom", color=INK, fontsize=10)
    a2.axvspan(1.069, 1.13, color=GRID, lw=0)
    a2.text(1.099, 22.5, "outside the\nlibrary", ha="center", va="top", color=INK2, fontsize=9)
    a2.axvline(1.10, color=ORANGE, lw=2.5)
    a2.text(1.103, 13, "true angle\n1.10°", color=INK, fontsize=10, va="center")
    a2.set_xticks([1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12]); a2.set_xlim(0.985, 1.13); a2.set_ylim(0, 24)
    a2.set_xlabel("twist angle the matcher returns (°)"); a2.set_ylabel("fits (of 48)")
    a2.set_title("Where the fits land when the truth is 0.04° above the library:\n94 % inside the grid, posterior still ≥ 0.89 confident",
                 loc="left", fontsize=11)
    fig.text(0.01, -0.07, f"Real data, same failure (log 31): Wong et al. 2020 Ext. Data Fig. 4b, authors {EXT4B['authors']:.2f}° "
             f"(outside the grid) -> spectral match {EXT4B['spectral']:.2f}°; the same-device gate lever arm gives "
             f"{EXT4B['lever']:.3f} ± {EXT4B['lever_sd']:.3f}°.", color=INK, fontsize=10.5, ha="left")
    _save(fig, "a_offgrid.png")


def main():
    OUT.mkdir(exist_ok=True)
    fig_temperature(); fig_offgrid()


if __name__ == "__main__":
    main()

"""Finding B: restricting to landing particles sharpens the fingerprint.

Three panels, in the order the argument has to be made:

  A  why.      Residents sit at or below this dataset's own localisation-noise
               floor, so their motion is unresolved rather than slow; and their
               share is condition-dependent, which tilts the comparison.
  B  what.     Per-descriptor effect size for Omicron vs Wuhan, all tracks vs
               landing only, over the usable window band.
  C  control.  The same for NL63 +- UV, which must NOT inflate.

    python figure_landing.py

Reads out/landing_verdict.csv (landing_scan.py) and recomputes the W = 40 track
table for panel A. Writes out/fig12_landing_restriction.png.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures  # noqa: E402  (shared rcParams + palette)
import analyze  # noqa: E402
import sarsfp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
OUT = HERE / "out"
ROOT = HERE.parent
CALU = "Calu-3"
LAND_C, ALL_C = figures.SLOT[0], "#9aa0a6"
RES_C = figures.SLOT[1]


def panel_a(ax, ax2):
    m, _ = analyze.track_table(40, root=ROOT)
    land = sarsfp.load(ROOT).tracks.set_index("track_id")["in_land_analysis"]
    m["land"] = m["track_id"].map(land)
    x = m["log_msd1"].dropna()
    bins = np.linspace(np.nanpercentile(x, 0.2), np.nanpercentile(x, 99.8), 70)
    for sel, c, lab in [(m.land, LAND_C, "lands during the movie"),
                        (~m.land, RES_C, "already on the surface")]:
        v = m.loc[sel, "log_msd1"].dropna()
        ax.hist(v, bins=bins, density=True, color=c, alpha=0.55,
                label=f"{lab}  (n={len(v):,})", zorder=3)

    # the dataset's own noise floor, from the stillest 5 % of tracks per well
    nf = analyze.noise_floor(m)
    lo = np.log10(4 * nf.sigma_floor_um.min() ** 2)
    hi = np.log10(4 * nf.sigma_floor_um.max() ** 2)
    ax.axvspan(lo, hi, color=figures.INK2, alpha=0.18, zorder=1)
    ax.text((lo + hi) / 2, ax.get_ylim()[1] * 0.52, "localisation\nnoise floor",
            ha="center", va="center", fontsize=8.5, color=figures.INK2)
    ax.set_xlabel("log$_{10}$ MSD(1 frame) / µm²   (W = 40)")
    ax.set_ylabel("density")
    ax.set_title("A · residents are unresolved, not slow", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    figures._grid(ax, "y")

    # inset: resident share per Calu-3 condition and day
    cal = m[m.cell_line == CALU]
    sh = (1 - cal.groupby(["replicate", "condition"]).land.mean()).unstack(0) * 100
    sh.index = [i.replace(f"{CALU} / ", "") for i in sh.index]
    sh = sh.loc[["Wuhan", "Omicron BA.1", "NL63 active", "NL63 inactive"]]
    y = np.arange(len(sh))
    ax2.barh(y - 0.19, sh["D1"], 0.36, color=figures.SLOT[0], label="day 1")
    ax2.barh(y + 0.19, sh["D2"], 0.36, color=figures.SLOT[2], label="day 2")
    ax2.set_yticks(y)
    ax2.set_yticklabels(sh.index, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("resident share of tracks / %", fontsize=9)
    ax2.set_title("…and their share tilts the comparison", fontsize=10)
    ax2.legend(frameon=False, fontsize=8.5)
    figures._grid(ax2, "x")


def panel_bc(ax, v, contrast, title, show_legend=False, order=None,
             ylabels=True):
    g = v[v.contrast == contrast]
    a = g[g.population == "all"].set_index("feature")
    l = g[g.population == "landing_landseg"].set_index("feature")
    feats = (l["median_effect_sd_band"].sort_values().index if order is None
             else order)
    y = np.arange(len(feats))
    av = a.reindex(feats)["median_effect_sd_band"].to_numpy()
    lv = l.reindex(feats)["median_effect_sd_band"].to_numpy()
    arob = a.reindex(feats)["robust_band"].fillna(False).to_numpy()
    lrob = l.reindex(feats)["robust_band"].fillna(False).to_numpy()

    ax.axvspan(0, 1, color=figures.GRID, alpha=0.65, zorder=0)
    ax.axvline(1.13, color=figures.INK2, lw=0.9, ls=":", zorder=1)
    for i, (p, q) in enumerate(zip(av, lv)):
        ax.plot([p, q], [i, i], color=ALL_C, lw=1.4, zorder=2)
    ax.scatter(av, y, s=34, color=ALL_C, zorder=3, label="all tracks")
    ax.scatter(lv, y, s=46, color=LAND_C, zorder=4, label="landing only")
    for i in np.where(lrob)[0]:
        ax.scatter(lv[i], i, s=180, facecolors="none", edgecolors=figures.SLOT[2],
                   lw=2.0, zorder=5)
    for i in np.where(arob)[0]:
        ax.scatter(av[i], i, s=180, facecolors="none", edgecolors=figures.SLOT[2],
                   lw=1.2, ls=":", zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels(figures.pretty(list(feats)) if ylabels else [],
                       fontsize=9)
    ax.set_ylim(-0.7, len(feats) - 0.3)
    ax.set_xlabel("effect / well-to-well SD   (median over W ≤ 80)")
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, 3.7)
    figures._grid(ax, "x")
    if show_legend:
        h = [plt.Line2D([], [], marker="o", ls="none", color=ALL_C, label="all tracks"),
             plt.Line2D([], [], marker="o", ls="none", color=LAND_C,
                        label="landing only"),
             plt.Line2D([], [], marker="o", ls="none", mfc="none",
                        mec=figures.SLOT[2], mew=2, ms=11, label="robust")]
        ax.legend(handles=h, frameon=False, fontsize=8.5, loc="lower right")


def main():
    v = pd.read_csv(OUT / "landing_verdict.csv")
    fig = plt.figure(figsize=(12.6, 8.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0],
                          height_ratios=[1.0, 1.35], wspace=0.30, hspace=0.42)
    panel_a(fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]))

    # both lower panels share one descriptor order and one label column
    g = v[(v.contrast == "Omicron vs Wuhan (Calu-3)") &
          (v.population == "landing_landseg")]
    order = list(g.set_index("feature")["median_effect_sd_band"].sort_values().index)
    panel_bc(fig.add_subplot(gs[1, 0]), v, "Omicron vs Wuhan (Calu-3)",
             "B · the virus contrast sharpens", show_legend=True, order=order)
    panel_bc(fig.add_subplot(gs[1, 1]), v, "NL63 active vs inactive (Calu-3)",
             "C · control: it must not, and does not", order=order, ylabels=False)
    fig.text(0.5, 0.045,
             "Shaded band: below one well-to-well SD. Dotted line: 1.13 SD, the "
             "difference two genuine replicate wells already show. "
             "Rings mark pairs robust at every window of the band.",
             ha="center", fontsize=9, color=figures.INK2, style="italic")
    out = OUT / "fig12_landing_restriction.png"
    fig.savefig(out, bbox_inches="tight")
    print("->", out)


if __name__ == "__main__":
    main()

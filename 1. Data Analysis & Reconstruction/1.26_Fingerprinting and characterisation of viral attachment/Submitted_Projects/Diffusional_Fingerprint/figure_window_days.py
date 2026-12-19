"""The window sweep, with the two imaging days drawn separately.

fig8 panel B plots the mean of the two days, so the day structure is invisible
and the curve appears to change sign with W. It does not: one day crosses zero
and the other never does, and the crossing happens above W = 80, where the
retention has collapsed and the well-to-well SD has inflated. This figure shows
the same contrast with the days kept apart, for all tracks and for the landing
population.

    python figure_window_days.py

Reads out/landing_scan.csv (landing_scan.py). Writes out/fig13_window_days.png.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = HERE / "out"
BAND_MAX = 80
FEATS = ["log_msd1", "log_Rg"]
DAYS = {"240305_Calu3_D1": ("5 March (day 1)", figures.SLOT[0]),
        "240313_Calu3_D2": ("13 March (day 2)", figures.SLOT[1])}


def per_day_long(df: pd.DataFrame) -> pd.DataFrame:
    """Explode the `per_day` string into one row per day, in well-SD units."""
    rows = []
    for r in df.itertuples():
        if (not isinstance(r.per_day, str) or not np.isfinite(r.well_noise_sd)
                or r.well_noise_sd == 0):
            continue
        for m in re.finditer(r"([\w]+):([+-][\d.]+)", r.per_day):
            rows.append(dict(population=r.population, feature=r.feature,
                             window=r.window, day=m.group(1),
                             effect_sd=float(m.group(2)) / r.well_noise_sd))
    return pd.DataFrame(rows)


def main():
    con = pd.read_csv(OUT / "landing_scan.csv")
    con = con[con.contrast == "Omicron vs Wuhan (Calu-3)"]
    long = per_day_long(con)

    pops = [("all", "all tracks"), ("landing_landseg", "landing particles only")]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.1), sharey=True)
    for ax, (pop, title) in zip(axes, pops):
        g = long[long.population == pop]
        wins = sorted(g.window.unique())
        ax.axhspan(-1, 1, color=figures.GRID, alpha=0.6, zorder=0)
        ax.axhline(0, color=figures.INK2, lw=1.0, zorder=1)
        ax.axvspan(BAND_MAX, max(wins) * 1.08, color="#f3c6c6", alpha=0.45, zorder=0)
        for day, (lab, c) in DAYS.items():
            for feat, ls, mk in [("log_msd1", "-", "o"), ("log_Rg", "--", "s")]:
                h = g[(g.day == day) & (g.feature == feat)].sort_values("window")
                if h.empty:
                    continue
                ax.plot(h.window, h.effect_sd, ls, color=c, marker=mk, ms=5,
                        lw=1.9, zorder=3,
                        label=f"{lab} · {figures.PRETTY[feat]}")
        ax.set_xscale("log")
        ax.set_xticks(wins)
        ax.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
        ax.set_xlim(min(wins) * 0.92, max(wins) * 1.08)
        ax.set_xlabel("window W / localisations")
        ax.set_title(title, fontsize=10)
        figures._grid(ax, "y")
    axes[0].set_ylabel("Omicron − Wuhan  /  well-to-well SD")
    axes[1].text(BAND_MAX * 1.06, axes[1].get_ylim()[1] * 0.93,
                 "outside the\nusable band", fontsize=8.5, color="#a33",
                 va="top", ha="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(handles=h, frameon=False, fontsize=9, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, -0.10))
    fig.text(0.5, -0.19,
             "Shaded grey: below one well-to-well SD. Day 2 (orange) never crosses "
             "zero at any window. Only day 1 does — and with landing particles both "
             "descriptors stay negative across the whole usable band, crossing only "
             "beyond it, where 77–93 % of tracks have been discarded and the "
             "well-to-well SD has inflated 2.7×.",
             ha="center", fontsize=9, color=figures.INK2, style="italic")
    fig.tight_layout()
    out = OUT / "fig13_window_days.png"
    fig.savefig(out, bbox_inches="tight")
    print("->", out)


if __name__ == "__main__":
    main()

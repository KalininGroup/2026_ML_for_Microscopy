"""Presentation figure for Task 2: temporal complexity before and after
duration control.  Reads saved tables only."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from final import common as C

T = C.OUT / "tables"
POPS = [("P1_Calu3_D1_S24", "Calu-3 · day 1 · 23.9 ms"),
        ("P4a_Calu3_D2_S24", "Calu-3 · day 2 · 23.9 ms"),
        ("P5_LLC_D1_S20_t0", "LLC-MK2 · day 1 · 20 ms · t0")]
COL = {"Wuhan": "#1f6f8b", "Omicron": "#b5651d", "NL63_active": "#4a7c3f",
       "NL63_inactive": "#8c6ea8"}
ORDER = ["Wuhan", "Omicron", "NL63_active", "NL63_inactive"]
STRATA = C.DUR_LABELS[1:]            # the <0.5 s stratum is too sparse to plot

W = pd.read_csv(T / "t2_metrics_by_well.csv")
S = pd.read_csv(T / "t2_duration_cell_support.csv")
RAW = pd.read_csv(T / "t2_raw_contrasts.csv")
STD = pd.read_csv(T / "t2_standardised_contrasts.csv")
FW = pd.read_csv(T / "t2_fixed_window_contrasts.csv")

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 140})
fig, axes = plt.subplots(3, 3, figsize=(13.2, 10.6))

for j, (pk, title) in enumerate(POPS):
    # ---- row A: raw equal-well fraction, wells as dots
    ax = axes[0][j]
    w = W[W.population == pk]
    conds = [c for c in ORDER if c in set(w.group)]
    for i, c in enumerate(conds):
        v = w.loc[w.group == c, "multistate"].to_numpy() * 100
        ax.bar(i, v.mean(), color=COL[c], alpha=.35, width=.65)
        ax.scatter(np.full(v.size, i) + np.linspace(-.13, .13, max(v.size, 1)),
                   v, s=34, color=COL[c], edgecolor="white", zorder=3)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds, rotation=20, ha="right")
    ax.set_title(title, fontsize=9.5, loc="left", fontweight="bold")
    if j == 0:
        ax.set_ylabel("A. multi-state trajectories (%)\n"
                      "uncontrolled, each dot = one well")
    ax.grid(axis="y", alpha=.25)

    # ---- row B: fraction within duration strata
    ax = axes[1][j]
    s = S[(S.population == pk) & (S.supported)]
    for c in conds:
        xs, ys = [], []
        for k, st in enumerate(STRATA):
            v = s[(s.group == c) & (s.dur_bin == st)].multistate.to_numpy() * 100
            if v.size:
                ax.scatter(np.full(v.size, k) + (conds.index(c) - 1.5) * .06,
                           v, s=16, color=COL[c], alpha=.55, zorder=2)
                xs.append(k); ys.append(v.mean())
        if xs:
            ax.plot(xs, ys, color=COL[c], lw=1.8, label=c, zorder=3)
    ax.set_xticks(range(len(STRATA)))
    ax.set_xticklabels(STRATA)
    ax.set_xlabel("observation duration of the trajectory")
    if j == 0:
        ax.set_ylabel("B. multi-state trajectories (%)\n"
                      "within duration strata (wells with ≥15)")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(alpha=.25)

    # ---- row C: how the SARS-CoV-2 - NL63 contrast changes with control
    ax = axes[2][j]
    pairs = [(a, b) for a in ("Wuhan", "Omicron") for b in
             ("NL63_active", "NL63_inactive")]
    methods = [("uncontrolled", RAW, None, "metric", "multistate", "o"),
               ("duration-standardised", STD, None, "metric", "multistate", "s"),
               ("first 1 s", FW, 1.0, "metric", "fw_multistate", "^"),
               ("first 2 s", FW, 2.0, "metric", "fw_multistate", "D")]
    x0 = 0
    ticks, labels = [], []
    drawn = set()
    for pa, (a, b) in enumerate(pairs):
        vals = []
        for mi, (name, tab, win, mc, mv, mk) in enumerate(methods):
            t = tab[(tab.population == pk) & (tab.a == a) & (tab.b == b)
                    & (tab[mc] == mv)]
            if win is not None:
                t = t[(t.window_s == win) & (t.min_overlap_s == 0.1)]
            if t.empty:
                continue
            r = t.iloc[0]
            face = COL[a] if bool(r.complete_well_separation) else "white"
            ax.scatter(x0 + mi * .2, r["diff"] * 100, marker=mk, s=52,
                       facecolor=face, edgecolor=COL[a], linewidth=1.6,
                       zorder=3,
                       label=name if name not in drawn else None)
            drawn.add(name)
            vals.append(r["diff"] * 100)
        if vals:
            ticks.append(x0 + .3)
            labels.append(f"{a}\n− {b.replace('NL63_', 'NL63 ')}")
        x0 += 1.25
    ax.axhline(0, color="#555", lw=1)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=6.8)
    if j == 0:
        ax.set_ylabel("C. difference in multi-state fraction (pp)\n"
                      "filled = every well of one condition above the other")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.grid(axis="y", alpha=.25)

fig.suptitle("Does SARS-CoV-2 show more temporal heterogeneity than NL63 "
             "independently of observation duration?",
             fontsize=11.5, x=0.01, ha="left", fontweight="bold")
fig.text(0.01, 0.945,
         "Equal-well weighted; replicate unit = well. Duration is observation "
         "duration, not attachment lifetime. Restricting by duration can itself "
         "select different subpopulations.",
         fontsize=8, color="#444", ha="left")
fig.tight_layout(rect=[0, 0, 1, .935])
p = C.OUT / "figures" / "fig1_temporal_complexity_duration_control.png"
fig.savefig(p, bbox_inches="tight")
print("wrote", p)

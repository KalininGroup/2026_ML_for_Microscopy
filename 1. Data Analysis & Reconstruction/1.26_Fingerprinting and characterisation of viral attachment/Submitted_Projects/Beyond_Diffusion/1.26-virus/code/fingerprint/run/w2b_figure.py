"""Figure 2 - immobile episode heterogeneity.  Reads saved w2_* tables only."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(r"C:\PROJECT_ROOT\cleaned_data\final_interaction_patterns_v1")
T, F = OUT / "tables", OUT / "figures"
COL = {"Wuhan": "#1f6f8b", "NL63_active": "#4a7c3f", "NL63_inactive": "#8c6ea8"}
LAB = {"Wuhan": "Wuhan", "NL63_active": "NL63 active", "NL63_inactive": "NL63 inactive"}
MIN_W = 15

EP = pd.read_csv(T / "w2_immobile_episodes.csv")
BYD = pd.read_csv(T / "w2_by_duration_stratum.csv")
HZ = pd.read_csv(T / "w2_immobile_exit_hazard.csv")
PFB = pd.read_csv(T / "w2_label_vs_boundary_check.csv")


def wccdf(e):
    """Equal-well weighted CCDF (each well contributes equally)."""
    w = 1.0 / e.groupby("well_id").dur.transform("size")
    o = np.argsort(e.dur.to_numpy())
    d, ww = e.dur.to_numpy()[o], w.to_numpy()[o]
    ww = ww / ww.sum()
    return d, 1 - np.cumsum(ww) + ww


fig, axs = plt.subplots(2, 3, figsize=(15.5, 8.6))
LS = {"complete": "-", "right_trunc": "--", "entire": ":"}
for ax, pop, ttl in [(axs[0, 0], "D2", "A  Calu-3 day 2 (23.9 ms)"), (axs[0, 1], "LLC", "B  LLC-MK2 (20 ms)")]:
    for g in ["Wuhan", "NL63_active", "NL63_inactive"]:
        for k, ls in LS.items():
            e = EP[(EP["pop"] == pop) & (EP.group == g) & (EP.klass == k)]
            cnt = e.groupby("well_id").size()
            e = e[e.well_id.isin(cnt[cnt >= MIN_W].index)]
            if len(e) < 30:
                continue
            x, y = wccdf(e)
            ax.step(x, y, where="post", color=COL[g], ls=ls, lw=1.8 if k != "complete" else 1.3,
                    label=f"{LAB[g]} - {k.replace('_', ' ')}" if True else None)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(5e-3, 1.05); ax.set_xlim(0.1, 65)
    ax.axvline(59.9, color="#999", lw=0.8); ax.text(52, 0.012, "movie\nlength", fontsize=7, color="#666", ha="right")
    ax.set_xlabel("observed immobile-episode duration (s)"); ax.set_ylabel("fraction of episodes longer (equal-well)")
    ax.set_title(ttl + "\nsolid: both ends seen | dashed: ends immobile | dotted: whole track", fontsize=8, loc="left")
    ax.legend(fontsize=6, ncol=2, frameon=False, loc="lower left")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

# C: what follows an immobile episode whose onset was observed
ax = axs[0, 2]
ons = EP[~EP.klass.isin(["entire", "left_trunc"])]
xs, labs, x = [], [], 0.0
for pop, pl in [("D1", "Calu-3 D1"), ("D2", "Calu-3 D2"), ("LLC", "LLC")]:
    for g in ["Wuhan", "NL63_active", "NL63_inactive"]:
        e = ons[(ons["pop"] == pop) & (ons.group == g)]
        t = e.groupby(["well_id", "right"]).size().unstack(fill_value=0)
        t = t[t.sum(axis=1) >= MIN_W]
        if t.empty:
            continue
        fr = t.div(t.sum(axis=1), axis=0).mean() * 100
        b = 0
        for r, c in [("mobile", "#4aa3c7"), ("confined", "#d98e04"), ("end", "#bdbdbd")]:
            v = fr.get(r, 0.0)
            ax.bar(x, v, bottom=b, color=c, width=0.8, edgecolor="white", lw=0.4)
            if v >= 8:
                ax.text(x, b + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=6.5)
            b += v
        xs.append(x); labs.append(f"{pl}\n{LAB[g].replace('NL63 ', '')}\nn={len(e)}"); x += 1
    x += 0.7
ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=5.8); ax.set_ylabel("% of episodes (equal-well)")
from matplotlib.patches import Patch
ax.legend([Patch(color="#4aa3c7"), Patch(color="#d98e04"), Patch(color="#bdbdbd")],
          ["then mobile", "then confined", "track ends while immobile (censored)"],
          fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3)
ax.set_title("C  Next state after an immobile episode with observed onset", fontsize=8.5, loc="left")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

# D: entire-immobile fraction by total-duration stratum
ax = axs[1, 0]
order = ["<0.5 s", "0.5-1 s", "1-2 s", "2-5 s", ">=5 s"]
for pop, ls in (("D2", "-"), ("LLC", "--")):
    for g in ["Wuhan", "NL63_active", "NL63_inactive"]:
        d = BYD[(BYD.outcome == "entire") & (BYD.population == pop) & (BYD.group == g)].set_index("dur_bin").reindex(order)
        if d.eqwell_pct.notna().sum() < 2:
            continue
        ax.plot(range(5), d.eqwell_pct, ls, marker="o", ms=4, color=COL[g], label=f"{LAB[g]} ({'Calu-3 D2' if pop == 'D2' else 'LLC'})")
ax.set_xticks(range(5)); ax.set_xticklabels(order, fontsize=8); ax.set_xlabel("total trajectory duration stratum"); ax.set_ylabel("% of trajectories entirely immobile")
ax.legend(fontsize=6.5, frameon=False)
ax.set_title("D  Whole-track immobility within comparable duration", fontsize=8.5, loc="left")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

# E: censoring-aware immobile-exit hazard by dwell band
ax = axs[1, 1]
bands = ["0-0.5s", "0.5-1s", "1-2s", "2-5s", "5-10s", ">=10s"]
for pop, ls in (("D2", "-"), ("LLC", "--")):
    for g in ["Wuhan", "NL63_active", "NL63_inactive"]:
        h = HZ[(HZ.cause == "any") & (HZ.population == pop) & (HZ.group == g)].set_index("band").reindex(bands)
        if h.hazard_per_s_eqwell.notna().sum() < 3:
            continue
        ax.plot(range(6), h.hazard_per_s_eqwell, ls, marker="o", ms=4, color=COL[g], label=f"{LAB[g]} ({'Calu-3 D2' if pop == 'D2' else 'LLC'})")
ax.set_yscale("log"); ax.set_xticks(range(6)); ax.set_xticklabels(bands, fontsize=8)
ax.set_xlabel("time already spent immobile (episodes with observed onset)"); ax.set_ylabel("exit hazard (per s)")
ax.legend(fontsize=6.5, frameon=False)
ax.set_title("E  Immobile-exit hazard (right-censored at track end)", fontsize=8.5, loc="left")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

# F: PF07-type tracks vs the end of the movie
ax = axs[1, 2]
combos = [("D1", "PF07", "Wuhan", "PF07\nWuhan"), ("D1", "other_long(non-PF07)", "Wuhan", "other long\nWuhan"),
          ("D1", "long>=10s", "NL63_inactive", "long\ninactive"),
          ("D2", "PF07", "Wuhan", "PF07\nWuhan"), ("D2", "other_long(non-PF07)", "Wuhan", "other long\nWuhan"),
          ("D2", "long>=10s", "NL63_inactive", "long\ninactive")]
x = 0
for i, (pop, sub, g, lab) in enumerate(combos):
    r = PFB[(PFB.population == pop) & (PFB.subset == sub) & (PFB.group == g)]
    if r.empty:
        continue
    r = r.iloc[0]
    ax.bar(x - 0.2, r.touches_movie_end_pct, 0.38, color=COL[g], edgecolor="white")
    ax.bar(x + 0.2, r.ends_while_immobile_pct, 0.38, color=COL[g], alpha=0.45, edgecolor="white")
    ax.text(x, -9, lab, ha="center", va="top", fontsize=6.5)
    ax.text(x - 0.2, r.touches_movie_end_pct + 1.5, f"{r.touches_movie_end_pct:.0f}", ha="center", fontsize=6.5)
    x += 1
    if i == 2:
        x += 0.6
ax.text(1.0, 108, "Calu-3 D1", ha="center", fontsize=8); ax.text(4.6, 108, "Calu-3 D2", ha="center", fontsize=8)
ax.legend([Patch(color="#777"), Patch(color="#777", alpha=0.45)], ["track reaches movie end", "track ends while immobile"],
          fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.88), ncol=2)
ax.set_xticks([]); ax.set_ylim(0, 122); ax.set_ylabel("% of trajectories >=10 s (equal-well)")
ax.set_title("F  Do long immobile tracks outlast the movie?", fontsize=8.5, loc="left")
for s in ["top", "right", "bottom"]:
    ax.spines[s].set_visible(False)

fig.suptitle("Figure 2 - Observed immobile episodes are heterogeneous (observation duration, not binding lifetime)", fontsize=10.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.02, 1, 0.96))
fig.savefig(F / "fig2_immobile_episodes.png", dpi=150)
print("saved fig2")

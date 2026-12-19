"""Figure 1 (transition fingerprints) + presentation extract.  Reads saved w1_* tables only."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

OUT = Path(r"C:\PROJECT_ROOT\cleaned_data\final_interaction_patterns_v1")
T, F = OUT / "tables", OUT / "figures"
COL = {"Wuhan": "#1f6f8b", "Omicron": "#b5651d", "NL63_active": "#4a7c3f", "NL63_inactive": "#8c6ea8"}
STCOL = {"immobile": "#3b3b3b", "confined": "#d98e04", "free": "#4aa3c7", "directed": "#b5446e"}

M = pd.read_csv(T / "w1_motif_contrasts_all.csv")
TP = pd.read_csv(T / "w1_transition_probability_by_condition.csv")
TC = pd.read_csv(T / "w1_time_course_within_wells.csv")

MOTIFS = ["F>C", "C>I", "I>C", "I>F", "F>C>F", "F>I>F", "I>mob>I", "F>C>I", "C>D>C"]
COLS = [("D1", "Wuhan", "NL63_inactive", "W-inact\nD1"), ("D2", "Wuhan", "NL63_inactive", "W-inact\nD2"),
        ("LLC", "Wuhan", "NL63_inactive", "W-inact\nLLC"), ("D1", "Wuhan", "NL63_active", "W-act\nD1"),
        ("LLC", "Wuhan", "NL63_active", "W-act\nLLC"), ("CL_active_S20_t0", "Calu-3", "LLC", "Calu-LLC\nactive")]

def cell(outcome, den, pop, a, b):
    x = M[(M.variant == "final") & (M.window == "full") & (M.control == "standardised") & (M.outcome == outcome)
          & (M.denominator == den) & (M.population == pop) & (M.a == a) & (M.b == b)]
    if x.empty:
        return np.nan, "", 0
    r = x.iloc[0]
    sep = bool(r.complete_well_separation) and min(r.n_wells_a, r.n_wells_b) >= 2
    return r.diff_pp, "*" if sep else "", int(min(r.k_a, r.k_b))

fig = plt.figure(figsize=(16, 9.6))
gs = GridSpec(2, 3, width_ratios=[1.25, 1.15, 1.0], hspace=0.42, wspace=0.28, left=0.075, right=0.985, top=0.93, bottom=0.075)

# ---- A: heat-map (all-trajectory and multi-state denominators)
ax = fig.add_subplot(gs[:, 0])
rows = [(m, "all") for m in MOTIFS] + [(m, "ms") for m in MOTIFS]
Z = np.full((len(rows), len(COLS)), np.nan); S = [[""] * len(COLS) for _ in rows]; K = np.zeros((len(rows), len(COLS)), int)
for i, (m, den) in enumerate(rows):
    for j, (pop, a, b, _) in enumerate(COLS):
        Z[i, j], S[i][j], K[i, j] = cell(m, den, pop, a, b)
vmax = 12
im = ax.imshow(np.clip(Z, -vmax, vmax), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
for i in range(len(rows)):
    for j in range(len(COLS)):
        if np.isnan(Z[i, j]):
            ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="#888")
        else:
            thin = K[i, j] < 15
            ax.text(j, i, f"{Z[i, j]:+.1f}{S[i][j]}", ha="center", va="center", fontsize=7.5,
                    color="#999" if thin else "black", style="italic" if thin else "normal")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f"{m}" for m, _ in rows], fontsize=8)
ax.set_xticks(range(len(COLS))); ax.set_xticklabels([c[3] for c in COLS], fontsize=7.5)
ax.axhline(len(MOTIFS) - 0.5, color="black", lw=1.5)
ax.text(-0.16, 0.75, "all eligible trajectories", transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=8.5)
ax.text(-0.16, 0.25, "multi-state trajectories only", transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=8.5)
ax.axvline(4.5, color="black", lw=1.5)
ax.set_title("A  Motif prevalence contrasts (pp, duration-standardised)\n* complete well separation (>=2 wells/side); grey: <15 positives",
             fontsize=8, loc="left")
fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="percentage points")

# ---- B: transition probabilities P(to | from) by condition
ax = fig.add_subplot(gs[0, 1:])
bars = [("D2", "Wuhan", "Calu-3 D2\nWuhan\n(S24)"), ("D2", "NL63_inactive", "Calu-3 D2\ninactive\n(S24)"),
        ("LLC", "Wuhan", "LLC\nWuhan\n(S20)"), ("LLC", "NL63_active", "LLC\nactive\n(S20)"),
        ("LLC", "NL63_inactive", "LLC\ninactive\n(S20)")]
CALU_ACT = TP[(TP.population == "CL_active_S20_t0") & (TP.group == "Calu-3")]
if CALU_ACT.empty:
    CALU_ACT = TP[(TP.population == "CL_active_S20_t0")]
xs, labels, x = [], [], 0.0
for frm in ["free", "confined", "immobile"]:
    for pop, g, lab in bars:
        d = TP[(TP.population == pop) & (TP.group == g) & (TP.frm == frm)]
        bottom = 0
        for to in ["immobile", "confined", "free", "directed"]:
            v = d[d.to == to].p.sum() * 100 if len(d) else 0
            ax.bar(x, v, bottom=bottom, color=STCOL[to], width=0.8, edgecolor="white", lw=0.4)
            if v >= 9:
                ax.text(x, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if to in ("immobile", "directed") else "black")
            bottom += v
        xs.append(x); labels.append(lab); x += 1
    ax.text(x - 3, 107, f"from {frm}", ha="center", fontsize=9, weight="bold")
    x += 0.8
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=6.5); ax.set_ylim(0, 114); ax.set_ylabel("% of exits (equal-well mean)")
handles = [plt.Rectangle((0, 0), 1, 1, color=STCOL[s]) for s in ["immobile", "confined", "free", "directed"]]
ax.legend(handles, ["to immobile", "to confined", "to free", "to directed"], ncol=4, fontsize=7, loc="lower center",
          bbox_to_anchor=(0.5, -0.30), frameon=False)
ax.set_title("B  Next state after a given state (merged-run transitions; final states)", fontsize=8.5, loc="left")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

# ---- C: released | started restricted, per well
ax = fig.add_subplot(gs[1, 1])
for k, (pop, lab) in enumerate([("D1", "Calu-3 D1"), ("D2", "Calu-3 D2"), ("LLC", "LLC-MK2")]):
    for off, (g, key) in enumerate([("Wuhan", "a"), ("NL63_inactive", "b")]):
        x0 = k * 3 + off
        r = M[(M.variant == "final") & (M.window == "full") & (M.control == "raw") & (M.outcome == "released|startR")
              & (M.population == pop) & (M.a == "Wuhan") & (M.b == "NL63_inactive")]
        if r.empty:
            continue
        vals = [float(v) * 100 for v in str(r.iloc[0]["wells_" + key]).split(";")]
        ax.scatter(np.full(len(vals), x0) + np.linspace(-0.12, 0.12, len(vals)) * (len(vals) > 1), vals, s=36, color=COL[g], edgecolor="white", zorder=3)
        ax.hlines(np.mean(vals), x0 - 0.3, x0 + 0.3, color=COL[g], lw=2)
    ax.text(k * 3 + 0.5, -4.5, lab, ha="center", fontsize=8)
ax.set_xticks([]); ax.set_ylim(-7, 48); ax.set_ylabel("% of restricted-start trajectories\nthat later turn mobile (raw, per well)")
ax.scatter([], [], color=COL["Wuhan"], label="Wuhan"); ax.scatter([], [], color=COL["NL63_inactive"], label="NL63 inactive")
ax.legend(fontsize=7, frameon=False, loc="upper right")
ax.set_title("C  Restricted starts: later mobile?", fontsize=8.5, loc="left")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

# ---- D: within-well time course of immobile occupancy (duration-standardised)
ax = fig.add_subplot(gs[1, 2])
order = {"t0": 0, "30min": 30, "60min": 60}
for wid, g in TC.groupby("well_id"):
    g = g.assign(t=g.window.map(order)).sort_values("t")
    c = COL[g.condition.iloc[0]]
    ax.plot(g.t, g.imm_occ_std * 100, "-o", color=c, lw=1.4, ms=4, alpha=0.85)
ax.set_xticks([0, 30, 60]); ax.set_xlabel("imaging window after inoculation (min)"); ax.set_ylabel("immobile occupancy, %\n(duration-standardised)")
for k, c in enumerate(["Wuhan", "Omicron", "NL63_active", "NL63_inactive"]):
    ax.plot([], [], color=COL[c], label=c.replace("_", " "))
ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="lower right")
ax.set_title("D  Same well, later movies (exploratory)", fontsize=8.5, loc="left")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

fig.suptitle("Figure 1 - Motion-state sequence fingerprints (merged state runs, gap-aware; descriptive, not binding/unbinding)", fontsize=10.5, x=0.075, ha="left")
fig.savefig(F / "fig1_transition_fingerprints.png", dpi=170)
print("saved fig1")

# ---- presentation extract: strongest cross-population consistent contrasts
RK = pd.read_csv(T / "w1_consistent_contrasts.csv")
keep = RK[RK.same_sign_all_populations == True].copy()
keep["abs_min"] = keep.min_abs_std_diff_pp
keep = keep.sort_values(["robust", "n_separated_adequate", "abs_min"], ascending=False)
keep.drop(columns="abs_min").to_csv(T / "w1_strongest_cross_population_contrasts.csv", index=False)
print(keep.head(14)[["outcome", "denominator", "contrast", "populations", "std_diffs_pp", "robust"]].to_string(index=False))


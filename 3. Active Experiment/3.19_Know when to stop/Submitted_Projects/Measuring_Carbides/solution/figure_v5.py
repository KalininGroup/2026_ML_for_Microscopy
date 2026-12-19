"""v5 figures: error vs cost for the 25-model pool with the equal-budget controls, and
the stop rule on new microscopes (instrument test) for v4 C, the v5 rule-selected mix,
the pool without the transformer, and the full pool.

  python figure_v5.py  -> results_v5/figures/{error_vs_cost_v5pool,instruments_v5}.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAG = "v5pool"
ctl = json.load(open("results_v5/pool/controls.json"))
dec = json.load(open("results_v5/pool/decision_v5pool.json"))
arms = {a["arm"]: a for a in ctl["arms"]}
fig, ax = plt.subplots(figsize=(7.2, 3.9))
for name, lab in (("fixed: bse_low", "BSE low"), ("fixed: bse_low+se_low", "BSE low + SE low"),
                  ("fixed: bse_low+bse_high", "BSE low + high"),
                  ("fixed: bse_low+bse_high+se_low+se_high", "all four views")):
    a = arms[name]
    ax.scatter(a["cost_x"], a["mae_pp"], c="k", marker="s", s=28, zorder=3)
    off = (-28, -13) if lab == "all four views" else (6, 3)
    ax.annotate(lab, (a["cost_x"], a["mae_pp"]), textcoords="offset points", xytext=off, fontsize=7.5)
rnd = [a for a in ctl["arms"] if a["arm"].startswith("random SE")]
ax.errorbar([a["cost_x"] for a in rnd], [a["mae_pp"] for a in rnd],
            yerr=[[a["mae_pp"] - a["mae_min"] for a in rnd], [a["mae_max"] - a["mae_pp"] for a in rnd]],
            fmt="o", c="0.6", capsize=3, ms=4, label="SE low for random 1/2/3 of 4 regions (20 draws, range)")
inf = [a for a in ctl["arms"] if a["arm"].startswith("informed")]
ax.scatter([a["cost_x"] for a in inf], [a["mae_pp"] for a in inf], c="tab:blue", marker="D", s=26, zorder=3,
           label="same budget, SE low where the 25 models disagree most")
bh = arms["random BSE high on 2/4 (starter arm)"]
ax.errorbar(bh["cost_x"], bh["mae_pp"], yerr=[[bh["mae_pp"] - bh["mae_min"]], [bh["mae_max"] - bh["mae_pp"]]],
            fmt="^", c="0.6", capsize=3, ms=5, label="BSE high for random 2 of 4 (starter arm)")
for tol, mk in ((10.0, "*"), (5.0, "P")):
    p = dec["policies"][f"dp tol={tol} lambda=0.01"]
    ax.scatter(p["cost_mean"] / 419430.4, p["mae_accepted_macro"], c="tab:red", marker=mk, s=110, zorder=4,
               label=f"stop rule @ {tol:g} pp: accepts {p['accepted']}/12, {p['wrong_stops']} wrong (MAE of accepted)")
ax.axhline(ctl["training_mean_pp"], ls="--", c="0.4", lw=1)
ax.text(2.4, ctl["training_mean_pp"] + 0.3, "training mean 14.26 pp", fontsize=7.5, color="0.3")
ax.set_xscale("log"); ax.set_ylim(0, 16)
ax.set_xlabel("mean acquisition cost per region (× one BSE-low image; dwell × pixels)")
ax.set_ylabel("carbide area fraction MAE (pp)")
ax.set_title("v5 (pool of 25 models), 12 regions on held-out specimens", fontsize=10)
ax.legend(fontsize=6.6, loc="upper right", bbox_to_anchor=(0.995, 0.86), framealpha=0.95); ax.grid(alpha=0.3)
plt.tight_layout()
out = Path("results_v5/figures"); out.mkdir(parents=True, exist_ok=True)
plt.savefig(out / f"error_vs_cost_{TAG}.png", dpi=160)
plt.close()

# ---- instrument test: accepted and wrong stops on 125 new-microscope acquisitions
comb = json.load(open("results_v5/combine_v5.json"))["instrument_test"]
rob = json.load(open("results_v5/pool_robustness_v5.json"))
cands = [("v4 C", comb["C"]["crop"], None), ("v5 rule-selected", comb["selected"]["crop"], None),
         ("pool without\ntransformer", None, rob["pool(B,C,D,F)"]["instruments"]),
         ("v5: pool of all\n25 models", comb["pool(B,C,D,E,F)"]["crop"], None)]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for ax, tol in zip(axs, ("10", "5")):
    for i, (name, c, r) in enumerate(cands):
        acc, wr = (c[f"stop@{tol}"]["accepted"], c[f"stop@{tol}"]["wrong_stops"]) if c else r[tol]
        ax.barh(i, acc - wr, color="#4a7f8c", height=0.6)
        ax.barh(i, wr, left=acc - wr, color="#b5562f", height=0.6)
        ax.text(acc + 1, i, f"{acc} accepted, {wr} wrong", va="center", fontsize=7.5)
    ax.set_title(f"tolerance {tol} pp", fontsize=9)
    ax.set_xlim(0, 90); ax.set_xlabel("acquisition groups (of 125)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7.5)
axs[0].set_yticks(range(len(cands))); axs[0].set_yticklabels([c[0] for c in cands], fontsize=7.5)
axs[0].invert_yaxis()
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color="#4a7f8c", label="accepted, within tolerance"),
                    Patch(color="#b5562f", label="accepted, wrong")], fontsize=7.5, loc="lower center",
           ncol=2, frameon=False)
fig.suptitle("Held-out specimen on other microscopes and voltages (125 acquisitions)", fontsize=9.5)
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig(out / "instruments_v5.png", dpi=160)
print(out / f"error_vs_cost_{TAG}.png")

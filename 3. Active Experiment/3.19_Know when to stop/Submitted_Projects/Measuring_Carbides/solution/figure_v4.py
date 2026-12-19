"""Error vs cost for the recommended v4 ensemble, with the equal-budget controls.

  python figure_v4.py [TAG]   (TAG default v4C) -> results_v4/figures/error_vs_cost_TAG.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAG = sys.argv[1] if len(sys.argv) > 1 else "v4C"
ctl = json.load(open(f"results_v4/controls_{TAG}_ensemble/controls.json"))
dec = json.load(open(f"results_v4/decision_{TAG}_ensemble/decision_{TAG}.json"))
arms = {a["arm"]: a for a in ctl["arms"]}
fig, ax = plt.subplots(figsize=(7.2, 3.9))
for name, lab in (("fixed: bse_low", "BSE low"), ("fixed: bse_low+se_low", "BSE low + SE low"),
                  ("fixed: bse_low+bse_high", "BSE low + high"),
                  ("fixed: bse_low+bse_high+se_low+se_high", "all four views")):
    a = arms[name]
    ax.scatter(a["cost_x"], a["mae_pp"], c="k", marker="s", s=28, zorder=3)
    ax.annotate(lab, (a["cost_x"], a["mae_pp"]), textcoords="offset points", xytext=(6, 3), fontsize=7.5)
rnd = [a for a in ctl["arms"] if a["arm"].startswith("random SE")]
ax.errorbar([a["cost_x"] for a in rnd], [a["mae_pp"] for a in rnd],
            yerr=[[a["mae_pp"] - a["mae_min"] for a in rnd], [a["mae_max"] - a["mae_pp"] for a in rnd]],
            fmt="o", c="0.6", capsize=3, ms=4, label="SE low for random 1/2/3 of 4 regions (20 draws, range)")
inf = [a for a in ctl["arms"] if a["arm"].startswith("informed")]
ax.scatter([a["cost_x"] for a in inf], [a["mae_pp"] for a in inf], c="tab:blue", marker="D", s=26, zorder=3,
           label="same budget, SE low where seeds disagree most")
bh = arms["random BSE high on 2/4 (starter arm)"]
ax.errorbar(bh["cost_x"], bh["mae_pp"], yerr=[[bh["mae_pp"] - bh["mae_min"]], [bh["mae_max"] - bh["mae_pp"]]],
            fmt="^", c="0.6", capsize=3, ms=5, label="BSE high for random 2 of 4 (starter arm)")
for tol, mk in ((10.0, "*"), (7.5, "P")):
    p = dec["policies"][f"dp tol={tol} lambda=0.01"]
    ax.scatter(p["cost_mean"] / 419430.4, p["mae_accepted_macro"], c="tab:red", marker=mk, s=110, zorder=4,
               label=f"stop rule @ {tol:g} pp: accepts {p['accepted']}/12, {p['wrong_stops']} wrong (MAE of accepted)")
ax.axhline(ctl["training_mean_pp"], ls="--", c="0.4", lw=1)
ax.text(2.4, ctl["training_mean_pp"] + 0.3, "training mean 14.26 pp", fontsize=7.5, color="0.3")
ax.set_xscale("log"); ax.set_ylim(0, 16)
ax.set_xlabel("mean acquisition cost per region (× one BSE-low image; dwell × pixels)")
ax.set_ylabel("carbide area fraction MAE (pp)")
ax.set_title("v4 (5-seed ensemble), 12 regions on held-out specimens", fontsize=10)
ax.legend(fontsize=6.6, loc="lower left", bbox_to_anchor=(0.3, 0.02), framealpha=0.95); ax.grid(alpha=0.3)
plt.tight_layout()
out = Path("results_v4/figures"); out.mkdir(parents=True, exist_ok=True)
plt.savefig(out / f"error_vs_cost_{TAG}.png", dpi=160)
print(out / f"error_vs_cost_{TAG}.png")

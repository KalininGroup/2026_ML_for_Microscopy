"""Error-cost-coverage figure for the domain-shift scenario.

Usage: python eval/plot_domain_shift.py --config subset_v1  →  figures/domain_shift_<cfg>.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--config", default="subset_v1")
a = ap.parse_args()
S = json.loads((ROOT / f"results/domain_shift/{a.config}/summary.json").read_text())
CU = S["cost_unit"]
LAMS = S["objective"]["lambdas"]
SETS = [("starter_tiles", "In-domain tiles (4 starter views)"), ("shifted", "Instrument shift (496 ep.)"),
        ("llm_subset", "llm_subset (48 shifted ep.)")]
CURVES = [("calibrated_rule", "#257de0", "calibrated_rule (λ)"), ("rule_policy", "#f47230", "rule_policy (λ)"),
          ("random_matched", "#9c9c9c", "cost-matched random (λ)")]
POINTS = [("always_low", "#191919", "o", "always low"), ("always_high", "#191919", "s", "always high"),
          ("random_up@0.5", "#9c9c9c", "^", "random 50 % high"), ("oracle_view", "#008a17", "*", "oracle (infeasible)")]


def g(r, k):
    v = r[k]
    return v["mean"] if isinstance(v, dict) else v


fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for j, (key, title) in enumerate(SETS):
    res = S["sets"][key]
    ax, bx = axes[0, j], axes[1, j]
    for pol, col, lab in CURVES:
        rs = [res[f"{pol}@{lam}"] for lam in LAMS]
        xs = [g(r, "cost_proxy") / CU for r in rs]
        ax.plot(xs, [g(r, "utility@0.0") for r in rs], "-o", color=col, ms=4, lw=1.8, label=lab)
        bx.plot([g(r, "coverage") for r in rs], [g(r, "mae_pp") for r in rs], "-o", color=col, ms=4, lw=1.8)
        ax.annotate("λ=0", (xs[0], g(rs[0], "utility@0.0")), fontsize=7, color=col, xytext=(3, 3), textcoords="offset points")
    for pol, col, mk, lab in POINTS:
        r = res[pol]
        ax.scatter(g(r, "cost_proxy") / CU, g(r, "utility@0.0"), marker=mk, s=140 if mk == "*" else 60, color=col, label=lab, zorder=3,
                   edgecolor="white")
        bx.scatter(g(r, "coverage"), g(r, "mae_pp"), marker=mk, s=60, color=col, zorder=3, edgecolor="white")
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("mean cost per episode (10 µs views)")
    bx.set_xlabel("accepted coverage")
    bx.axhline(5, color="#666666", lw=0.8, ls="--")
    for x in (ax, bx):
        x.grid(color="#eeeeee"); x.set_axisbelow(True)
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
axes[0, 0].set_ylabel("mean utility (λ=0)")
axes[1, 0].set_ylabel("MAE of accepted (pp)")
axes[0, 0].legend(frameon=False, fontsize=7.5, loc="lower right")
fig.suptitle(f"Domain shift · segmenter {a.config} · macro per specimen (3 folds), tolerance 5 pp",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout()
out = ROOT / f"figures/domain_shift_{a.config}.png"
fig.savefig(out, dpi=130)
print(out)

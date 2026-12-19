"""Figure: per-ROI error (starter vs U-Net) and ensemble uncertainty vs error."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
cfg = "subset_v1"
pred = pd.read_csv(ROOT / f"results/seg/{cfg}/predictions.csv")
test = pred[pred.role == "test"]
fitted = {p["roi"]: p for p in json.loads((ROOT / "results/baselines/fitted/summary.json").read_text())["pilot_diagnostics"]}
otsu = {p["roi"]: p for p in json.loads((ROOT / "results/baselines/otsu/summary.json").read_text())["pilot_diagnostics"]}
pol = pd.read_csv(ROOT / f"results/policies/{cfg}/roi_results.csv")
tm = pol[pol.policy == "training_mean"].set_index("roi").error_pp

rois = sorted(test.roi.unique())
series = [
    ("training mean", [tm[r] for r in rois], "#9c9c9c"),
    ("starter fitted threshold · bse_low", [fitted[r]["bse_low"] for r in rois], "#f2a600"),
    ("starter Otsu · bse_low", [otsu[r]["bse_low"] for r in rois], "#f47230"),
    ("U-Net · bse_low", [test[(test.roi == r) & (test.view == "bse_low")].error_pp.item() for r in rois], "#257de0"),
    ("U-Net · bse_high", [test[(test.roi == r) & (test.view == "bse_high")].error_pp.item() for r in rois], "#0e3d7e"),
]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [2.2, 1]})
w = 0.16
x = np.arange(len(rois))
for k, (lab, vals, col) in enumerate(series):
    ax.bar(x + (k - 2) * w, vals, w * 0.9, color=col, label=lab)
ax.axhline(5, color="#191919", lw=1, ls="--")
ax.text(len(rois) - 0.5, 5.5, "tolerance 5 pp", ha="right", fontsize=8, color="#191919")
ax.set_xticks(x, [r.replace("Q980_", "Q").replace("_Overview", "_Ov").replace("_Detail", "_De") for r in rois],
              rotation=40, ha="right", fontsize=8)
ax.set_ylabel("|fraction error| (pp)")
ax.set_title("Error per region on the held-out specimen (3 folds)", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8, ncol=2)
ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False); ax2.spines[s].set_visible(False)

markers = {"bse_low": "o", "bse_high": "s", "se_low": "^", "se_high": "D"}
for role, col, lab in [("crossfit", "#9c9c9c", "cross-fit (1-specimen model)"), ("test", "#257de0", "test (2-specimen model)")]:
    d = pred[pred.role == role]
    for v, mk in markers.items():
        dv = d[d.view == v]
        ax2.scatter(100 * dv.fraction_std, dv.error_pp, s=22, marker=mk, color=col, alpha=0.75, edgecolor="white",
                    linewidth=0.6, label=f"{lab}" if v == "bse_low" else None)
ax2.set_xscale("symlog", linthresh=0.1)
ax2.axhline(5, color="#191919", lw=1, ls="--")
ax2.set_xlabel("std of the fraction across ensemble members (pp)")
ax2.set_ylabel("|error| (pp)")
s = json.loads((ROOT / f"results/seg/{cfg}/summary.json").read_text())
ax2.set_title(f"Uncertainty vs error · Spearman cross-fit {s['spearman_std_vs_error_crossfit']:.2f}, "
              f"test {s['spearman_std_vs_error_test']:.2f}", loc="left", fontsize=9)
ax2.legend(frameon=False, fontsize=8, loc="upper left")
ax2.text(0.99, 0.02, "shape = view (○ bse_low □ bse_high △ se_low ◇ se_high)", transform=ax2.transAxes,
         ha="right", fontsize=7, color="#666666")
ax2.grid(color="#eeeeee"); ax2.set_axisbelow(True)
fig.tight_layout()
out = ROOT / "figures/seg_subset_v1.png"
fig.savefig(out, dpi=140)
print(out)

"""Compact two-panel figure for the half-page summary of 1.12. Run from the repo root, isolated (untrusted data):
conda run -n microhack python -I results/track_q/summary_figure.py <data folder> <repeat_pairs.json> <out.png>

Left: agreement of two scans of one spot per detail size, measured against predicted from the single scans (pairs with
usable alignment). Right: lag grade from the error signal (`report_card.csv`) against the heights alone."""
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr
from copilot.quality import nhf
from copilot.quality.score import quality_score

INK, GREY, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
STYLE = {"Diana": (BLUE, "v"), "Clara": (BLUE, "o"), "Albert": (ORANGE, "s"), "Bob": (ORANGE, "^")}
pairs = [o for o in json.load(open(sys.argv[2]))["pairs"] if o["res"] < 1]
meas, pred = (np.array([o[k] for o in pairs]) for k in ("meas", "pred"))
who = np.array([o["a"].split("_")[0] for o in pairs])
card = {r["file"]: float(r["lag_grade"]) for r in csv.DictReader(open(Path(__file__).with_name("report_card.csv"), encoding="utf-8"))}
scans = [nhf.load_nhf(p) for p in nhf.list_files(Path(sys.argv[1]))]
err = np.array([card[d["name"]] for d in scans])
odd = np.array([quality_score(d["height_trace"], d["height_retrace"], pixel_size_nm=d["pixel_size_nm"])["lag_grade"] for d in scans])
ses = np.array([d["session"] for d in scans])

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), constrained_layout=True)
for a, x, y, g, size, lim in ((ax[0], pred, meas, who, 13, (-0.05, 1.03)), (ax[1], err, odd, ses, 30, (0.58, 0.74))):
    a.plot(lim, lim, color="#bbbbbb", lw=1, zorder=0)
    for name, (c, m) in STYLE.items():
        q = g == name
        a.scatter(x[q].ravel(), y[q].ravel(), s=size, color=c, marker=m, edgecolors="white", linewidths=0.5, label=name)
    a.set(xlim=lim, ylim=lim, aspect="equal")
    a.spines[["top", "right"]].set_visible(False)
ax[0].set(xlabel="agreement predicted from single scans", ylabel="agreement measured with a repeat scan")
ax[0].set_title("A  Does the detail come back?", loc="left", fontsize=10, weight="bold")
ax[1].set(xlabel="lag grade from the error signal", ylabel="lag grade from forward / backward heights")
ax[1].set_xticks(ax[1].get_yticks()[1:-1])
ax[1].set_title("B  Is the feedback too slow?", loc="left", fontsize=10, weight="bold")
fig.legend(*ax[1].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, markerscale=1.2)
fig.savefig(sys.argv[3], dpi=200)
print(f"A: {len(pairs)} pairs x {meas.shape[1]} detail sizes, r {pearsonr(pred.ravel(), meas.ravel())[0]:.3f}, median |difference| {np.median(abs(pred - meas)):.3f}, "
      f"90 % below {np.percentile(abs(pred - meas), 90):.3f}; B: {len(scans)} scans, r {pearsonr(err, odd)[0]:.2f}")

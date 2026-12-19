"""Draw the four figures in docs/confidence.md from the JSON results.   python scripts/confidence_figures.py <predictions.csv>"""
import json, sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]; R = root / "docs" / "confidence_results"; F = root / "docs" / "confidence_figures"; F.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 140, "savefig.bbox": "tight"})
BLUE, ORANGE, GREY = "#2a78d6", "#d9772a", "#8a8f98"

# 1. open-set separation
B = [r for r in json.load(open(R / "open_set_benchmark.json")) if r["stage"] == "Independent"]
fig, ax = plt.subplots(figsize=(7.2, 3.6)); names = ["lead", "top", "top+lead"]; lab = {"lead": "lead over runner-up\n(current gate)", "top": "top score itself", "top+lead": "both combined"}
for k, (kind, col) in enumerate((("graph removed", ORANGE), ("family removed", BLUE))):
    rs = {r["score"]: r for r in B if r["unknown"] == kind}
    y = [rs[n]["auroc"] for n in names]; lo = [y[i] - rs[n]["auroc_ci95"][0] for i, n in enumerate(names)]; hi = [rs[n]["auroc_ci95"][1] - y[i] for i, n in enumerate(names)]
    x = np.arange(3) + (k - .5) * .36
    ax.bar(x, y, .34, color=col, yerr=[lo, hi], capsize=3, label={"graph removed": "unknown is a close analogue (true graph removed)", "family removed": "unknown has a new core (whole family removed)"}[kind])
    for xi, yi in zip(x, y): ax.text(xi, .515, f"{yi:.2f}", ha="center", color="white", fontsize=10)
ax.axhline(.5, color=GREY, lw=1, ls="--"); ax.text(2.62, .505, "coin flip", color=GREY, fontsize=9, ha="right")
ax.set_xticks(range(3)); ax.set_xticklabels([lab[n] for n in names]); ax.set_ylim(.45, 1); ax.set_ylabel("AUROC: in library vs not\n(1.0 = perfect)")
ax.set_title("Can a score tell that the molecule is not in the library?  (162 held-out cases)", fontsize=11, loc="left"); ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.savefig(F / "open_set_auroc.png"); plt.close(fig)

# 2 and 3. calibration on held-out families and what a prior does
spec = importlib.util.spec_from_file_location("osc", root / "scripts" / "open_set_confidence.py"); osc = importlib.util.module_from_spec(spec); spec.loader.exec_module(osc)
d = pd.read_csv(sys.argv[1]); g = d[d.stage == "Independent"]; cal, te = g[g.split == "cal"], g[g.split == "test"]
model = osc.fit_stage(cal); p = osc.p_right(model, te.margin.values, 1.0); y = (te["rank"] == 1).values
fig, ax = plt.subplots(figsize=(4.6, 4.2)); edges = [0, .6, .75, .9, .95, 1.001]
for lo, hi in zip(edges[:-1], edges[1:]):
    k = (p >= lo) & (p < hi)
    if k.sum() >= 5:
        se = np.sqrt(max(y[k].mean() * (1 - y[k].mean()), 1e-4) / k.sum())
        ax.errorbar(p[k].mean(), y[k].mean(), yerr=1.96 * se, fmt="o", color=BLUE, capsize=3); ax.text(p[k].mean() + .012, y[k].mean() - .05, f"n={k.sum()}", fontsize=9, color=GREY)
ax.plot([.4, 1], [.4, 1], color=GREY, lw=1, ls="--"); ax.set_xlim(.4, 1.02); ax.set_ylim(.3, 1.05)
ax.set_xlabel("stated probability that the top pick is right"); ax.set_ylabel("share actually right"); ax.set_title("Held-out families, truth in library", fontsize=11, loc="left")
fig.savefig(F / "calibration_held_out.png"); plt.close(fig)

pis = np.linspace(.5, 1, 26); best = [np.max(osc.p_right(model, te.margin.values, q)) for q in pis]; share = [np.mean(osc.p_right(model, te.margin.values, q) >= .9) for q in pis]
fig, ax = plt.subplots(figsize=(5.4, 3.8)); ax.plot(pis, best, color=BLUE, lw=2, label="highest confidence any test case can get"); ax.plot(pis, share, color=ORANGE, lw=2, label="share of test cases given 90 % or more")
ax.axhline(.9, color=GREY, lw=1, ls="--"); ax.text(.5, .91, "90 %", color=GREY, fontsize=9); ax.set_xlabel("assumed chance that the true molecule is in the library"); ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0, .42))
ax.set_title("Confidence depends on how complete the library is", fontsize=11, loc="left"); fig.savefig(F / "confidence_vs_prior.png"); plt.close(fig)
json.dump(dict(pi=pis.tolist(), highest=np.array(best).tolist(), share_over_90=np.array(share).tolist()), open(R / "confidence_vs_prior.json", "w"))

# 4. image pair
T = json.load(open(R / "image_pair_calibration.json")); fig, ax = plt.subplots(figsize=(6.4, 3.6)); x = np.arange(len(T))
ax.bar(x - .27, [t["independent"]["mean_claimed"] for t in T], .26, color=ORANGE, label="stated, pixels treated as independent")
ax.bar(x, [t["aware"]["mean_claimed"] for t in T], .26, color=BLUE, label="stated, noise correlations measured")
ax.bar(x + .27, [t["aware"]["accuracy"] for t in T], .26, color=GREY, yerr=[1.96 * t["aware"]["accuracy_se"] for t in T], capsize=3, label="actually right")
ax.set_xticks(x); ax.set_xticklabels([{"white": "independent\nnoise", "smooth": "smoothed\nnoise", "lines": "scan-line\nnoise", "mismatch": "model does not\nmatch image"}[t["case"]] for t in T]); ax.set_ylim(.4, 1.12)
ax.set_ylabel("share"); ax.legend(frameon=False, fontsize=9, ncol=1, loc="upper left"); ax.set_title("Two candidates, one image: stated confidence vs reality (1000 trials each)", fontsize=11, loc="left")
fig.savefig(F / "image_pair_calibration.png"); plt.close(fig)
print("highest confidence at pi=0.75: %.2f, at 0.9: %.2f, at 0.5: %.2f" % (np.interp(.75, pis, best), np.interp(.9, pis, best), best[0]))

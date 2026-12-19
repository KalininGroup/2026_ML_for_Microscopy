"""Figures for bench_confusers.py.   python -P bench_figures.py <ResolveFusion> <results dir>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

rf, res_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
R = json.loads((res_dir / "bench_confusers.json").read_text())
fig_dir = res_dir.parent / "figures"; fig_dir.mkdir(exist_ok=True)
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": .8})

# 1. Which a-priori measure predicts a wrong top pick?
P = sorted(R["predictors"], key=lambda r: r["auroc"])
fig, ax = plt.subplots(figsize=(9, 4.2))
for y, r in enumerate(P):
    ours = "ours" in r["predictor"]; c = BLUE if ours else GREY
    ax.plot(r["ci95"], [y, y], color=c, lw=2, solid_capstyle="round"); ax.plot(r["auroc"], y, "o", ms=8, color=c, mec="white", mew=1.5)
    ax.text(r["ci95"][1] + .01, y, f"{r['auroc']:.2f}", va="center", color=INK, fontsize=9)
ax.axvline(.5, color=INK2, lw=1, ls="--"); ax.text(.505, -.45, "0.5 = says nothing", ha="left", color=INK2, fontsize=8)
ax.set_yticks(range(len(P))); ax.set_yticklabels([r["predictor"] for r in P], fontsize=8.5)
ax.set_xlim(.3, 1); ax.set_xlabel("AUROC for predicting a wrong top pick\n(95 % interval, 2000 resamples of molecules)")
ax.set_title(f"Difficulty lives in the library: look-alike similarity predicts errors\nn = {R['n_stacks']} simulated stacks, {R['when_wrong']['n_wrong']} wrong (Independent stage)", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(fig_dir / "1_predictors_auroc.png", dpi=160); plt.close(fig)

# 2. Top-1 by look-alike quartile
B = R["lookalike_bands"]
fig, ax = plt.subplots(figsize=(6, 3.4))
x = np.arange(len(B)); v = [b["top1"] * 100 for b in B]
ax.bar(x, v, width=.6, color=BLUE, zorder=2)
for i, b in enumerate(B):
    lo, hi = b["ci95"]; ax.plot([i, i], [lo * 100, hi * 100], color=INK, lw=1.4, zorder=3)
    ax.text(i, 3, f"{v[i]:.0f} %\nn = {b['n_stacks']}", ha="center", va="bottom", color="white", fontsize=9, fontweight="bold", zorder=4)
ax.set_xticks(x); ax.set_xticklabels([f"{b['band']}\nsim {b['sim_range'][0]:.4f}-{b['sim_range'][1]:.4f}" for b in B], fontsize=8)
ax.set_ylim(0, 105); ax.set_ylabel("top pick right, %"); ax.grid(axis="x", visible=False)
ax.set_title("Top-1 by how close the nearest library look-alike is", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(fig_dir / "2_top1_by_lookalike.png", dpi=160); plt.close(fig)

# 3. Library size and look-alike removal, same y-axis
S, Q = R["library_size"], R["confuser_removal"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
L = [s["library_size"] for s in S]; t = [s["top1"] * 100 for s in S]
a1.fill_between(L, [s["ci95"][0] * 100 for s in S], [s["ci95"][1] * 100 for s in S], color=BLUE, alpha=.18, lw=0)
a1.plot(L, t, "-o", color=BLUE, lw=2, ms=6, mec="white"); a1.set_xscale("log"); a1.set_xticks([2,5,10,20,50,100,192]); a1.set_xticklabels([2,5,10,20,50,100,192]); a1.minorticks_off()
a1.set_xlabel("library size\n(random candidates, truth always included)"); a1.set_ylabel("top pick right, %")
a1.set_title("Same method, same images: the score is set by\nhow many candidates it must beat", fontsize=9.5, loc="left")
for s in S:
    if s["library_size"] in (5, 20, 192): a1.annotate(f"{s['top1']*100:.0f} %", (s["library_size"], s["top1"] * 100), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=8.5, color=INK)
k = [q["nearest_lookalikes_removed"] for q in Q]; t2 = [q["top1"] * 100 for q in Q]
a2.fill_between(k, [q["ci95"][0] * 100 for q in Q], [q["ci95"][1] * 100 for q in Q], color=ORANGE, alpha=.18, lw=0)
a2.plot(k, t2, "-o", color=ORANGE, lw=2, ms=6, mec="white")
a2.set_xlabel("nearest look-alikes removed from the 192\n(ranked by noise-free image similarity)")
a2.set_title("Removing ONE molecule - each stack's nearest\nlook-alike - recovers most of the loss", fontsize=9.5, loc="left")
for q in Q[:2] + Q[-1:]: a2.annotate(f"{q['top1']*100:.0f} %", (q["nearest_lookalikes_removed"], q["top1"] * 100), textcoords="offset points", xytext=(6, -14), fontsize=8.5, color=INK)
a1.set_ylim(80, 101)
fig.tight_layout(); fig.savefig(fig_dir / "3_library_size_and_lookalikes.png", dpi=160); plt.close(fig)

# 4. The most confusable pairs: what the probe sees
lk = pd.read_csv(res_dir / "lookalikes.csv").sort_values("nn_sim", ascending=False)
pairs, seen = [], set()
for _, r in lk.iterrows():
    key = frozenset((r.id, r.nn_id))
    if key in seen: continue
    seen.add(key); pairs.append(r)
    if len(pairs) == 3: break
distinct = lk.iloc[-1]
rows = pairs + [distinct]
fig, axs = plt.subplots(len(rows), 3, figsize=(6.4, 2.1 * len(rows)))
for i, r in enumerate(rows):
    a = np.load(rf / "library" / f"{r.id}.npy")[1, 2]; b = np.load(rf / "library" / f"{r.nn_id}.npy")[1, 2]
    for ax, img, lab in ((axs[i, 0], a, r.id), (axs[i, 1], b, r.nn_id)):
        ax.imshow(img, cmap="gray"); ax.set_title(lab, fontsize=8); ax.axis("off")
    axs[i, 2].axis("off")
    axs[i, 2].text(0, .5, f"best image correlation\n{r.nn_sim:.4f}\n{'same core' if r.nn_same_core else 'different core'}" +
                   ("\n(most DISTINCT molecule,\nfor contrast)" if i == len(rows) - 1 else ""), fontsize=8.5, va="center", color=INK)
fig.suptitle("What the probe sees: noise-free simulated images (mid tip height)\nof the most confusable pairs in the 192-molecule library", fontsize=9.5, x=.02, ha="left")
fig.tight_layout(); fig.savefig(fig_dir / "4_confusable_pairs.png", dpi=150); plt.close(fig)
print("figures in", fig_dir)

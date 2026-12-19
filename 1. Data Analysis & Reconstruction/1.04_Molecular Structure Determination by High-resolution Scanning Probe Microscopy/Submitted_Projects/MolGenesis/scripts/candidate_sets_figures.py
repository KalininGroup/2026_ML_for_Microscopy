"""Figures for scripts/candidate_sets.py.   python scripts/candidate_sets_figures.py <results dir> <figure dir>"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
R = json.loads((src / "candidate_sets.json").read_text()); A = np.load(src / "candidate_sets_arrays.npz", allow_pickle=True)
INK, BLUE, ORANGE, GREY, RED = "#1f2933", "#2563a8", "#c2571a", "#8a94a0", "#b3261e"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY})
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw=dict(width_ratios=[1.35, 1]))
b = np.linspace(0.45, 1.0, 45)
ax[0].hist(A["top"], bins=b, color=BLUE, alpha=.75, label=f"simulated, true molecule in library (n={len(A['top'])})")
ax[0].hist(A["top_f"], bins=b, color=GREY, alpha=.6, label="simulated, whole family removed")
names = [str(n) for n in A["real_names"]]
for n, v in zip(names, A["real_top"]):
    known = n in ("PTCDA", "H2Pc", "repeat"); ax[0].plot([v, v], [0, 22 if known else 14], color=RED if not known else ORANGE, lw=1.8)
    if known: ax[0].text(v, 23, {"repeat": "H2Pc rpt"}.get(n, n), rotation=90, ha="center", va="bottom", fontsize=8, color=ORANGE)
ax[0].plot([], [], color=RED, lw=1.8, label="13 unknown measured fields"); ax[0].plot([], [], color=ORANGE, lw=1.8, label="3 measured control sets")
ax[0].set_xlabel("best match score of the top candidate (1 = identical pattern)"); ax[0].set_ylabel("simulated stacks"); ax[0].legend(frameon=False, fontsize=8.5, loc="upper left")
ax[0].set_title("Measured images match worse than anything in the benchmark", loc="left", fontsize=11)
P = sorted(R["confusable_group_pairs"], key=lambda r: r["mean_gap"])[:10][::-1]
ax[1].barh([r["pair"] for r in P], [r["mean_gap"] for r in P], color=BLUE)
for i, r in enumerate(P): ax[1].text(r["mean_gap"] + .001, i, f"rival wins {100*r['rival_wins']:.0f} %", va="center", fontsize=8.5)
ax[1].set_xlim(0, max(r["mean_gap"] for r in P) * 1.45); ax[1].set_xlabel("mean score gap between true molecule and same-core rival\n(smaller = harder to tell apart)")
ax[1].set_title("Side groups the method confuses (simulation)", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(out / "measured_vs_simulated_and_confusion.png", dpi=150); print("wrote figure")

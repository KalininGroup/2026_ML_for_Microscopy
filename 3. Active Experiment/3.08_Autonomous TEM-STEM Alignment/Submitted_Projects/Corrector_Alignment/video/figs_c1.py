# figures for the c1 video: assets/fig_eval05.png (official per-seed scores) and assets/fig_agent.png
# (agent v2's proposed step per round at 0.5 A). rerun after new eval or agent results
import json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
A = Path(__file__).resolve().parent / "assets"
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#333333", "#dddddd"
plt.rcParams.update({"font.size": 15, "font.family": "Calibri", "axes.edgecolor": "#999999",
                     "axes.spines.top": False, "axes.spines.right": False})

ep = json.load(open(ROOT / "align/results/eval05.json"))["episodes"]
sc = {t: [e["score"] for e in sorted(ep, key=lambda e: e["seed"]) if e["task"] == t] for t in ("tem-focus-stig", "corrector-ronch")}
x = np.arange(1, 11)
fig, ax = plt.subplots(figsize=(6.4, 5.2))
ax.bar(x - 0.2, sc["tem-focus-stig"], 0.38, color=BLUE, label=f"TEM focus + stigmation (mean {np.mean(sc['tem-focus-stig']):.1f})")
ax.bar(x + 0.2, sc["corrector-ronch"], 0.38, color=ORANGE, label=f"Corrector (mean {np.mean(sc['corrector-ronch']):.1f})")
ax.set_xticks(x); ax.set_xlabel("evaluation seed"); ax.set_ylabel("score"); ax.set_ylim(0, 130)
ax.yaxis.grid(color=GRID); ax.set_axisbelow(True)
ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=11.5)
ax.set_title("Official evaluate.py, seeds 1-10: leaderboard 94.0", fontsize=15, color=INK)
fig.savefig(A / "fig_eval05.png", dpi=150, bbox_inches="tight"); plt.close(fig)

runs = json.load(open(ROOT / "align/results/exp28_src0.5_dC10.0_medium_0-11.json"))
fig, ax = plt.subplots(figsize=(6.4, 5.2))
for i, r in enumerate(runs):
    s = [e["size"] for e in r["log"] if "size" in e]
    ok = r["E"] <= 2.6
    ax.plot(range(1, len(s) + 1), s, "-o", color=BLUE if ok else ORANGE, lw=2 if i == 0 else 1.2,
            ms=8 if i == 0 else 5, alpha=1 if i == 0 else 0.6, zorder=3 if i == 0 else 2)
ax.set_yscale("log"); ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("fine round")
ax.set_ylabel("proposed correction (π/4 units)")
ax.yaxis.grid(color=GRID, which="major"); ax.set_axisbelow(True)
ax.plot([], [], "-o", color=BLUE, label="aligned (9)"); ax.plot([], [], "-o", color=ORANGE, label="stopped short (3)")
ax.legend(frameon=False, loc="upper right", fontsize=13)
ax.set_title("Claude's fine-stage runs, 0.5 Å source, 12 films", fontsize=15, color=INK)
fig.savefig(A / "fig_agent.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print("ok")

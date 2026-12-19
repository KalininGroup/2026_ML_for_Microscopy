# figures for the c4 video: assets/fig_eval06.png (official per-seed scores, leaderboard 96.7) and
# assets/fig_agent3.png (agent v3: aligned and method chosen per source size). fig_twinfork.png comes from
# figs_c3.py, rerun after align/results/twinfork_final.txt
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
A = Path(__file__).resolve().parent / "assets"
BLUE, ORANGE, GREY, INK, GRID = "#257de0", "#f47230", "#b0b0b0", "#333333", "#dddddd"
plt.rcParams.update({"font.size": 15, "font.family": "Calibri", "axes.edgecolor": "#999999",
                     "axes.spines.top": False, "axes.spines.right": False})

ep = json.load(open(ROOT / "align/results/eval06.json"))["episodes"]
sc = {t: [e["score"] for e in sorted(ep, key=lambda e: e["seed"]) if e["task"] == t] for t in ("tem-focus-stig", "corrector-ronch")}
x = np.arange(1, 11)
fig, ax = plt.subplots(figsize=(6.4, 5.2))
ax.bar(x - 0.2, sc["tem-focus-stig"], 0.38, color=BLUE, label=f"TEM focus + stigmation ({np.mean(sc['tem-focus-stig']):.1f})")
ax.bar(x + 0.2, sc["corrector-ronch"], 0.38, color=ORANGE, label=f"Corrector, 28 images ({np.mean(sc['corrector-ronch']):.1f})")
ax.set_xticks(x); ax.set_xlabel("evaluation seed"); ax.set_ylabel("score"); ax.set_ylim(0, 100)  # the score tops out at 100
ax.yaxis.grid(color=GRID); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=12)
ax.set_title("Official evaluate.py, seeds 1-10: leaderboard 96.7", fontsize=15, color=INK)
fig.savefig(A / "fig_eval06.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# agent v3: per source size, episodes that used ring tuning vs scan only, and aligned count
rows = []
for s in ("0.05", "1.0", "2.0"):
    d = json.load(open(ROOT / f"align/results/twinagent_v3_src{s}_medium_1-10.json"))
    ring = sum(any(e.get("kind") == "ring" and e.get("action") == "apply" for e in x_["log"]) for x_ in d)
    rows.append((s, ring, len(d) - ring, sum(x_["success"] for x_ in d)))
fig, ax = plt.subplots(figsize=(6.4, 5.2))
lab = ["~0", "1", "2"]
ax.bar(lab, [r[1] for r in rows], 0.55, color=ORANGE, label="rings + scan check")
ax.bar(lab, [r[2] for r in rows], 0.55, bottom=[r[1] for r in rows], color=BLUE, label="scan only")
for i, r in enumerate(rows):
    ax.text(i, 10.3, f"{r[3]}/10 aligned", ha="center", fontsize=13, color=INK)
ax.set_ylim(0, 11.5); ax.set_ylabel("episodes, of 10"); ax.set_xlabel("source size, sd (Å)")
ax.yaxis.grid(color=GRID); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=12)
ax.set_title("Claude picks the method from the evidence", fontsize=15, color=INK)
fig.savefig(A / "fig_agent3.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print(rows)

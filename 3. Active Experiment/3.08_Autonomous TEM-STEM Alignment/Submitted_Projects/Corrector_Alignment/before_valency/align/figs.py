# slide figures from the saved results: loop convergence (exp04) and twin scores (eval01)
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14, "font.family": "Calibri"})

fig, ax = plt.subplots(figsize=(6.5, 4.8))
for line in open("align/results/exp04.txt"):
    E = [float(x) for x in re.findall(r"\s(\d+\.\d)", line.split("best")[0])]
    ax.plot(range(len(E)), E, "o-", color="#1f6f8b", alpha=0.6)
ax.axhline(2.6, color="#d9822b", ls="--")
ax.text(0.05, 2.8, "aligned (75)", color="#d9822b", va="bottom")
ax.set_yscale("log")
ax.set_xlabel("round (2 images each)")
ax.set_ylabel("phase error at 30 mrad (π/4)")
ax.set_title("two-image fit, 10 simulated episodes")
fig.tight_layout()
fig.savefig("align/results/fig_loop.png", dpi=150)
plt.close(fig)

rows = [l.split() for l in open("align/results/eval01_corrector.txt") if l.startswith("corrector-ronch")]
seeds = [int(r[2]) for r in rows]
sc = [int(r[4]) for r in rows]
fig, ax = plt.subplots(figsize=(6.5, 4.8))
ax.bar(seeds, sc, color="#1f6f8b")
ax.axhline(75, color="#d9822b", ls="--")
ax.text(10.6, 77, "aligned", color="#d9822b", ha="center")
ax.set_xticks(seeds)
ax.set_ylim(0, 105)
ax.set_xlabel("seed")
ax.set_ylabel("score")
ax.set_title(f"TEM-view corrector, mean {np.mean(sc):.1f} (baseline 0)")
fig.tight_layout()
fig.savefig("align/results/fig_twin_scores.png", dpi=150)

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
TASKS = ["S1-a", "S1-b", "S1-c"]
LABELS = ["S1-a\n15 kV, 2 nm", "S1-b\n5 kV, 4 nm", "S1-c\n15 kV, 10 nm"]
RUNS = {"template": "results/baseline/%s_results.json", "this solution": "results/%s_results.json"}
COLORS = {"template": "#9aa0a6", "this solution": "#2a6fdb"}
OUT = "figures/fig1_scores.png"

# --- collect ---
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
x = np.arange(len(TASKS))
for k, (name, pat) in enumerate(RUNS.items()):
    sc, tm = [], []
    for t in TASKS:
        rows = json.load(open(pat % t))["results"]
        sc.append([r["score"] for r in rows])
        tm.append([r["instrument_s"] for r in rows])
    sc = np.array(sc)
    tm = np.array(tm)
    off = (k - 0.5) * 0.38
    ax[0].bar(x + off, sc.mean(1), 0.36, color=COLORS[name], label=name)
    ax[1].bar(x + off, tm.mean(1), 0.36, color=COLORS[name], label=name)
    for i in range(len(TASKS)):
        ax[0].scatter([x[i] + off] * sc.shape[1], sc[i], s=14, color="#222222", zorder=3)
        ax[0].text(x[i] + off, sc[i].mean() + 0.03, "%.2f" % sc[i].mean(), ha="center", fontsize=9)
        ax[1].text(x[i] + off, tm[i].mean() * 1.08, "%.0f s" % tm[i].mean(), ha="center", fontsize=9)
ax[0].set_ylim(0, 1.25)
ax[0].set_ylabel("score (pass x 1 / (1 + t / 60 s))")
ax[0].set_title("Score, seeds 3, 7, 12 (dots), stage errors on")
ax[1].set_yscale("log")
ax[1].set_ylabel("instrument time (s)")
ax[1].set_title("Instrument time")
for a in ax:
    a.set_xticks(x)
    a.set_xticklabels(LABELS)
ax[0].legend(fontsize=9, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("saved", OUT)

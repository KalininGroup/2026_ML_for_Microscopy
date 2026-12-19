import io
import json
import contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import temview_kit as tk
import submission

# --- settings ---
OUT = "figures/"
SEED = 1
RESULTS = {"this work": ["results/ronch_seeds_1_30.json", "results/tem_seeds_1_30.json"],
           "public baseline": ["results/baseline_ronch_seeds_1_10.json", "results/baseline_tem_seeds_1_30.json"]}
COL = {"this work": "#2a6fdb", "public baseline": "#8a8a8a"}
INK = "#333333"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9a9a9a",
                     "axes.spines.top": False, "axes.spines.right": False})

# --- figure 1: score per seed, both tasks ---
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
for k, task in enumerate(["corrector-ronch", "tem-focus-stig"]):
    ax = axs[k]
    for j, (name, paths) in enumerate(RESULTS.items()):
        eps = json.load(open(paths[k]))["episodes"]
        sc = np.array([e["score"] for e in eps])
        x = j + np.random.default_rng(1).uniform(-0.18, 0.18, len(sc))
        ax.scatter(x, sc, s=14, color=COL[name], alpha=0.8)
        ax.plot([j - 0.3, j + 0.3], [sc.mean()] * 2, color=INK, lw=1.5)
        ax.text(j + 0.33, sc.mean(), "%.1f" % sc.mean(), va="center", fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(list(RESULTS))
    ax.set_xlim(-0.5, 1.8)
    ax.set_ylim(-5, 105)
    ax.set_title(task, fontsize=9)
axs[0].set_ylabel("score per seed (true optics)")
fig.tight_layout()
fig.savefig(OUT + "fig1_scores.png", dpi=200)

# --- one corrector episode: Ronchigram before and after, and the estimates per cycle ---
m = tk.connect()
m.set(kV=200)
info = m.challenge("corrector-ronch", seed=SEED)
before = m.acquire().arrays["pattern"]
score0 = m.score()
task = {"id": "corrector-ronch", "target": info["target"], "task": info["task"], "budget": 150}
sealed = tk.Sealed(m, budget=150, knob_cs_um=0.0)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    submission.align(sealed, task)
after = m.acquire().arrays["pattern"]
score = m.score()
m.end_challenge()
est = []
for line in buf.getvalue().splitlines():
    if line.startswith("iter"):
        p = line.split("est")[1].replace("nm", "").replace("um", "").split()
        vals = [float(p[i]) for i in (1, 3, 5, 7, 9, 11)]
        est.append(vals)
est = np.abs(np.array(est))
print("seed", SEED, "score", score["score"], "flat", score["flat_mrad"])

fig = plt.figure(figsize=(7.2, 2.6))
ax1 = fig.add_axes([0.0, 0.05, 0.25, 0.85])
ax2 = fig.add_axes([0.25, 0.05, 0.25, 0.85])
ax3 = fig.add_axes([0.6, 0.18, 0.38, 0.72])
ax1.imshow(before, cmap="gray")
ax1.set_title("start: flat %.0f mrad" % score0["flat_mrad"], fontsize=8)
ax2.imshow(after, cmap="gray")
ax2.set_title("after 136 acquisitions: %.0f mrad" % score["flat_mrad"], fontsize=8)
for a in (ax1, ax2):
    a.axis("off")
labels = ["C1 (nm)", "A1 (nm)", "B2 (nm)", "A2 (nm)", "C3 (um)", "A3 (um)"]
colors = ["#2a6fdb", "#7a5195", "#e07b28", "#c0392b", "#2e9d5b", "#8a8a8a"]
for i in range(6):
    ax3.semilogy(np.arange(len(est)), est[:, i] + 1e-3, color=colors[i], lw=1.3, label=labels[i])
ax3.set_xlabel("measure-and-correct cycle")
ax3.set_ylabel("measured aberration")
ax3.legend(frameon=False, fontsize=6.5, ncol=2)
fig.savefig(OUT + "fig2_episode.png", dpi=200)
print("saved 2 figures in", OUT)

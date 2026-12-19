import csv
import json
import subprocess
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
OUT = "figures/"
SCORER = glob.glob("/home/claude/next/TEM-view-hackathon-2026/challenges/05*/score_origin.py")[0]
BASELINE = "results/baseline_predictions.csv"
MINE = "predictions.csv"
DEV_TRUTH = "results/dev_truth.csv"
EXTRAS = "results/extras.json"
COL = {"sample": "#2a6fdb", "instrument": "#e07b28", "beam": "#c0392b", "grey": "#8a8a8a"}
INK = "#333333"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9a9a9a",
                     "axes.spines.top": False, "axes.spines.right": False})

# --- dev scores with the official scorer ---
cases = {r["case"]: r for r in csv.DictReader(open("data/cases.csv"))}
dev = {r["case"]: r["origin"] for r in csv.DictReader(open("data/dev_labels.csv"))}
with open(DEV_TRUTH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "split", "specimen", "origin"])          # dev labels in the scorer's format
    for c, o in dev.items():
        w.writerow([c, "test", cases[c]["specimen"], o])
with open("results/always_sample.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "origin"])
    for c in cases:
        w.writerow([c, "sample"])
scores = {}
for name, path in [("always sample", "results/always_sample.csv"),
                   ("public baseline", BASELINE), ("this work", MINE)]:
    txt = subprocess.run(["python3", SCORER, path, DEV_TRUTH], capture_output=True, text=True).stdout
    scores[name] = json.loads(txt.replace("'", '"'))
print(scores)

# --- figure 1: dev score ---
fig, ax = plt.subplots(figsize=(6.0, 2.8))
names = list(scores)
for j, key in enumerate(["all", "contested", "final"]):
    vals = [scores[n][key] for n in names]
    x = np.arange(len(names)) + (j - 1) * 0.26
    bars = ax.bar(x, vals, 0.24, color=["#c9c9c9", "#8a8a8a", "#2a6fdb"][j],
                  label=["all cases", "graphene + apoferritin", "final score"][j])
    for xi, v in zip(x, vals):
        ax.text(xi, v + 1.5, "%.0f" % v, ha="center", fontsize=7, color=INK)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names)
ax.set_ylabel("macro-F1 x 100 (30 dev cases)")
ax.set_ylim(0, 105)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
fig.tight_layout()
fig.savefig(OUT + "fig1_dev_score.png", dpi=200)

# --- figure 2: beam damage from physics (graphene knock-on, apoferritin dose) ---
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
for k, sp in enumerate(["gr", "bio"]):
    ax = axs[k]
    for c, r in cases.items():
        if r["specimen"] != sp:
            continue
        x = float(r["dose_e_per_A2_per_s"])
        jit = np.random.default_rng(int(c[-3:])).uniform(-1, 1)
        y = float(r["kV"]) + 8 * jit if sp == "gr" else jit
        if c in dev:
            ax.scatter(x, y, s=28, color=COL[dev[c]], zorder=3)
        else:
            ax.scatter(x, y, s=28, facecolor="none", edgecolor=INK, lw=0.8, zorder=2)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("dose rate (e/A^2/s)")
    if sp == "gr":
        ax.axhline(86, color=INK, lw=0.8, ls="--")
        ax.text(0.03, 0.45, "C knock-on threshold, about 86 kV", fontsize=7, transform=ax.transAxes)
        ax.set_ylim(50, 230)
        ax.set_title("graphene", fontsize=9)
        ax.set_ylabel("accelerating voltage (kV)")
    else:
        ax.axvline(1.2, color=INK, lw=0.8, ls="--")
        ax.text(0.62, 0.92, "1.2 e/A^2/s:\nabout 10 e/A^2\nby the last frame", fontsize=7,
                transform=ax.transAxes, va="top")
        ax.set_ylim(-1.6, 1.6)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title("apoferritin in ice", fontsize=9)
for o in ["sample", "instrument", "beam"]:
    axs[1].scatter([], [], s=28, color=COL[o], label="dev: " + o)
axs[1].scatter([], [], s=28, facecolor="none", edgecolor=INK, label="test (unlabelled)")
fig.legend(frameon=False, fontsize=7, loc="lower center", ncol=4)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT + "fig2_beam_physics.png", dpi=200)

# --- figure 3: what the twin-trained detector catches, and how many frames it needs ---
ex = json.load(open(EXTRAS))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.6, 1]})
kinds = list(ex["recall_by_kind"])
vals = [ex["recall_by_kind"][k] for k in kinds] + [ex["sample_correct"]]
labels = ["focus\nstep", "astig.\nstep", "unlogged\ndrift", "hot\npixels", "gain\nline", "dead\nspot",
          "sample\n(no change)"]
colors = [COL["instrument"]] * len(kinds) + [COL["sample"]]
axs[0].bar(range(len(vals)), np.array(vals) * 100, color=colors, width=0.65)
axs[0].set_xticks(range(len(vals)))
axs[0].set_xticklabels(labels, fontsize=7)
axs[0].set_ylabel("correct (%), synthetic, out-of-fold")
axs[0].set_ylim(0, 100)
fr = sorted(ex["accuracy_by_frames"], key=int)
axs[1].plot([int(f) for f in fr], [ex["accuracy_by_frames"][f] * 100 for f in fr], "o-",
            color=COL["sample"], lw=2)
axs[1].set_xticks([3, 4, 5])
axs[1].set_xlabel("frames used")
axs[1].set_ylabel("sample vs instrument accuracy (%)")
axs[1].set_ylim(40, 100)
fig.tight_layout()
fig.savefig(OUT + "fig3_synthetic.png", dpi=200)
print("saved 3 figures in", OUT)

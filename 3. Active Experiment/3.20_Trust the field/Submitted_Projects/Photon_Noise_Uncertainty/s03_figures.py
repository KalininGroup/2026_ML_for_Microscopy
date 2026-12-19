import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

# --- settings ---
OUT = "figures"
POL = ["fixed 4 pairs", "fixed 16 pairs", "starter quality gate", "ours"]
COL = ["#bdbdbd", "#7a7a7a", "#d9822b", "#2a78c8"]
COUNTS = [1, 2, 5, 15, 50, 150]
VIS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.6]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs(OUT, exist_ok=True)
rows = list(csv.DictReader(open("results/test/measurements.csv")))

# --- figure 1: accepted-correct, wrong accepts and frame cost on held-out test scenes ---
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
for k, kind in enumerate(["clean", "drift", "biased_reference"]):
    good = []
    wrong = []
    frames = []
    for p in POL:
        r = [x for x in rows if x["policy"] == p and x["kind"] == kind]
        good.append(sum(x["good_accept"] == "True" for x in r))
        wrong.append(sum(x["wrong_accept"] == "True" for x in r))
        frames.append(np.mean([float(x["frames"]) for x in r]))
    xs = np.arange(len(POL))
    ax[k].bar(xs, good, color=COL, label="correct accepts")
    ax[k].bar(xs, wrong, bottom=good, color=COL, alpha=0.35, hatch="///", edgecolor="#d94f2b",
              label="wrong accepts")
    for i in range(len(POL)):
        ax[k].text(xs[i], good[i] + wrong[i], "%d/%d\n%.0f fr" % (good[i], wrong[i], frames[i]),
                   ha="center", va="bottom", fontsize=6.5)
    ax[k].set_xticks(xs)
    ax[k].set_xticklabels(["fix 4", "fix 16", "gate", "ours"], fontsize=7.5)
    ax[k].set_title({"clean": "clean (252 scenes)", "drift": "specimen drift (18)",
                     "biased_reference": "biased reference (18)"}[kind], fontsize=8.5)
    ax[k].set_ylim(0, max(np.array(good) + np.array(wrong)) * 1.35 + 1)
ax[0].set_ylabel("accepted scenes")
fig.tight_layout()
fig.savefig(OUT + "/f1_policies.png", dpi=200)
plt.close(fig)

# --- figure 2: where each policy accepts, on the count x visibility grid (clean test) ---
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for k, p in enumerate(["starter quality gate", "ours"]):
    acc = np.zeros((len(VIS), len(COUNTS)))
    fr = np.zeros((len(VIS), len(COUNTS)))
    for i, v in enumerate(VIS):
        for j, c in enumerate(COUNTS):
            r = [x for x in rows if x["policy"] == p and x["kind"] == "clean"
                 and float(x["visibility"]) == v and float(x["counts"]) == c]
            acc[i, j] = np.mean([x["decision"] == "accept" for x in r])
            fr[i, j] = np.mean([float(x["frames"]) for x in r])
    im = ax[k].imshow(acc, cmap="Blues", vmin=0, vmax=1, origin="lower", aspect="auto")
    for i in range(len(VIS)):
        for j in range(len(COUNTS)):
            ax[k].text(j, i, "%.0f" % fr[i, j], ha="center", va="center", fontsize=6.5,
                       color="w" if acc[i, j] > 0.5 else "k")
    ax[k].set_xticks(range(len(COUNTS)))
    ax[k].set_xticklabels(COUNTS)
    ax[k].set_yticks(range(len(VIS)))
    ax[k].set_yticklabels(VIS)
    ax[k].set_xlabel("counts per pixel per frame")
    ax[k].set_title(("starter quality gate" if k == 0 else "ours") + ": accept rate, numbers = mean frames",
                    fontsize=8)
ax[0].set_ylabel("fringe visibility")
fig.colorbar(im, ax=ax, fraction=0.03)
fig.savefig(OUT + "/f2_decision_map.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# --- figure 3: calibration of our photon-noise standard error, synthetic and experimental ---
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
z = []
for split in ["validation", "test"]:
    for q in json.load(open("results/%s/zscores.json" % split)):
        if q["kind"] == "clean" and q["visibility"] >= 0.1 and q["counts"] >= 5:
            z.append(q["z"])
z = np.clip(np.array(z), -5, 5)
ax[0].hist(z, bins=np.linspace(-5, 5, 26), density=True, color="#2a78c8", alpha=0.8)
xg = np.linspace(-5, 5, 200)
ax[0].plot(xg, norm.pdf(xg), "k", lw=1.2)
ax[0].set_xlabel("(estimate - truth) / predicted SE")
ax[0].set_title("synthetic: %d scenes, sd %.2f" % (len(z), z.std()), fontsize=8.5)
pub = json.load(open("results/public/noise_model_check.json"))
for det, mk in [("Counting", "o"), ("Linear", "s")]:
    r = [q for q in pub if q["group"].startswith(det)]
    o = np.array([q["observed_rad"] for q in r])
    ax[1].scatter([q["poisson_rad"] for q in r], o, marker=mk, facecolors="none",
                  edgecolors="#d9822b", label=det + ", Poisson model")
    ax[1].scatter([q["measured_floor_rad"] for q in r], o, marker=mk, color="#2a78c8", s=14,
                  label=det + ", measured noise floor")
lim = [1e-3, 0.4]
ax[1].plot(lim, lim, "k--", lw=0.8)
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlim(lim)
ax[1].set_ylim(1e-3, 0.06)
ax[1].set_xlabel("predicted phase noise (rad)")
ax[1].set_ylabel("observed, vacuum (rad)")
ax[1].set_title("38 public vacuum pairs", fontsize=8.5)
ax[1].legend(frameon=False, fontsize=6)
fig.tight_layout()
fig.savefig(OUT + "/f3_calibration.png", dpi=200)
plt.close(fig)
print("saved figures")

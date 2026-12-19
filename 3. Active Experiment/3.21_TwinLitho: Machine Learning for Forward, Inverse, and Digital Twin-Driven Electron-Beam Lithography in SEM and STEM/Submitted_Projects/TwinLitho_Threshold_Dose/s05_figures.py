import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from dataclasses import replace
from twinlitho import TwinLitho, PRESETS, geometry

# --- settings ---
OUT = "figures"
SPLITS = ["Held-out layouts", "Unseen bowties", "Process shift", "Fresh shifts"]
METHODS = ["Uniform", "Physics 35", "ML + refine 5", "Ours ML + refine 60",
           "Ours SoftDev", "Ours SoftDev robust"]
COLORS = ["#bdbdbd", "#8c8c8c", "#5a5a5a", "#9ecae1", "#2a78c8", "#d9822b"]
ERR_CMAP = ListedColormap(["#ffffff", "#2a78c8", "#d94f2b", "#e8e8e8"])
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs(OUT, exist_ok=True)
summ = json.load(open("results/summary.json"))
shift_an = json.load(open("results/shift_analysis.json"))
fb = json.load(open("results/feedback.json"))
twin = json.load(open("results/twin/twin_summary.json"))

# --- figure 1: benchmark IoU, all splits ---
fig, ax = plt.subplots(figsize=(7.2, 2.9))
w = 0.13
for j in range(len(METHODS)):
    vals = [summ[s][METHODS[j]]["IoU"] for s in SPLITS]
    xs = np.arange(len(SPLITS)) + (j - 2.5) * w
    ax.bar(xs, vals, w * 0.92, color=COLORS[j], label=METHODS[j])
ax.set_xticks(np.arange(len(SPLITS)))
ax.set_xticklabels(SPLITS)
ax.set_ylabel("mean IoU")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
fig.tight_layout()
fig.savefig(OUT + "/f1_benchmark.png", dpi=200)
plt.close(fig)

# --- figure 2: target, dose, developed and error maps (rings 101) ---
process = replace(PRESETS["SEM", "PMMA/Si"], dx=2, dy=-1)
nom = TwinLitho(process)
shifted = TwinLitho(replace(process, dx=4, dy=0, gain=0.87, core=1.35))
doses = np.load("results/example_doses.npz")
mask = geometry("rings", 101, 80, 0.5).astype(bool)
fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.6))
rowsdef = [("Physics 35 (starter)", doses["rings101_Physics_35"], nom),
           ("Ours SoftDev, nominal", doses["rings101_Ours_SoftDev"], nom),
           ("Ours SoftDev robust, process shift", doses["rings101_Ours_SoftDev_robust"], shifted)]
for i in range(3):
    title, d, tw = rowsdef[i]
    dev = tw.forward(d) >= 1
    err = np.zeros(mask.shape, int)
    err[mask & ~dev] = 1       # missed exposure
    err[~mask & dev] = 2       # unintended exposure
    err[mask & dev] = 3        # correct
    iou = (mask & dev).sum() / max((mask | dev).sum(), 1)
    ax[i, 0].imshow(mask, cmap="gray_r", origin="lower")
    im = ax[i, 1].imshow(d, cmap="magma", vmin=0, vmax=4, origin="lower")
    ax[i, 2].imshow(dev, cmap="gray_r", origin="lower")
    ax[i, 3].imshow(err, cmap=ERR_CMAP, vmin=0, vmax=3, origin="lower")
    ax[i, 0].set_ylabel(title, fontsize=7.5)
    ax[i, 3].set_title("IoU %.2f" % iou, fontsize=8)
    for a in ax[i]:
        a.set_xticks([])
        a.set_yticks([])
for j, h in enumerate(["target", "dose (threshold units)", "developed", "error: blue missed, red extra"]):
    ax[0, j].set_title(h if j != 3 else ax[0, 3].get_title() + "\n" + h, fontsize=8)
fig.colorbar(im, ax=ax[:, 1], fraction=0.05, pad=0.02)
fig.savefig(OUT + "/f2_failure_maps.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# --- figure 3: what breaks under shift, and calibration feedback ---
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.5, 1]})
conds = ["nominal", "drift only", "gain only", "core only", "gain + core", "full shift"]
plans = ["nominal plan", "robust plan", "oracle: gain+core known, drift not", "oracle: full shift known"]
pcol = ["#2a78c8", "#d9822b", "#9ecae1", "#555555"]
for j in range(len(plans)):
    vals = [shift_an[plans[j]][c] for c in conds]
    ax[0].bar(np.arange(len(conds)) + (j - 1.5) * 0.2, vals, 0.18, color=pcol[j], label=plans[j])
ax[0].set_xticks(np.arange(len(conds)))
ax[0].set_xticklabels(conds, rotation=25, ha="right")
ax[0].set_ylabel("held-out IoU")
ax[0].legend(frameon=False, fontsize=6.5, loc="upper center", ncol=2)
ax[0].set_ylim(0, 1.35)
ax[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax[0].set_title("Starter process shift, decomposed", fontsize=9)
names = list(fb)
a = [fb[n]["iou_nominal_plan"] for n in names]
b = [fb[n]["iou_feedback_plan"] for n in names]
ax[1].bar(np.arange(len(names)) - 0.2, a, 0.38, color="#2a78c8", label="nominal plan")
ax[1].bar(np.arange(len(names)) + 0.2, b, 0.38, color="#3a9e5f", label="after 1 calibration exposure")
ax[1].set_xticks(np.arange(len(names)))
ax[1].set_xticklabels([n.replace("fresh ", "F") for n in names], rotation=25, ha="right")
ax[1].set_ylim(0, 1.35)
ax[1].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax[1].legend(frameon=False, fontsize=6.5, loc="upper center", ncol=1)
ax[1].set_title("Feedback: fit gain, core, drift", fontsize=9)
fig.tight_layout()
fig.savefig(OUT + "/f3_shift_feedback.png", dpi=200)
plt.close(fig)

# --- figure 4: digital twin, planned vs delivered, quantisation ---
m = np.load("results/twin/bowtie_50pA_maps.npz")
fig = plt.figure(figsize=(7.2, 2.7))
panels = [("target", m["target"], "gray_r", None), ("planned dose", m["planned"], "magma", 4),
          ("delivered (50 pA)", m["delivered"], "magma", 4), ("executed pattern", m["executed_mask"], "gray_r", None)]
for i in range(4):
    a = fig.add_axes([0.01 + 0.13 * i, 0.12, 0.125, 0.7])
    a.imshow(panels[i][1], cmap=panels[i][2], vmin=0, vmax=panels[i][3], origin="lower")
    a.set_title(panels[i][0], fontsize=7.5)
    a.set_xticks([])
    a.set_yticks([])
a = fig.add_axes([0.6, 0.2, 0.38, 0.65])
rows = [r for r in twin["drive"] if r["layout"] == "lines 2026"]
cur = sorted(set(r["current_pA"] for r in rows))
for j, (name, col) in enumerate([("v2 physics inverse", "#8c8c8c"), ("ours", "#2a78c8"),
                                 ("ours, instrument-aware", "#3a9e5f")]):
    vals = [[r["executed_IoU"] for r in rows if r["method"] == name and r["current_pA"] == c][0] for c in cur]
    a.bar(np.arange(len(cur)) + (j - 1) * 0.27, vals, 0.25, color=col, label=name)
a.set_xticks(np.arange(len(cur)))
a.set_xticklabels(["%.0f pA" % c for c in cur])
a.set_ylabel("executed IoU (lines)")
a.set_ylim(0, 1.05)
a.legend(frameon=False, fontsize=6.5, loc="upper right", bbox_to_anchor=(1.0, 1.25), ncol=3)
fig.savefig(OUT + "/f4_digital_twin.png", dpi=200)
plt.close(fig)
print("saved figures")

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

# --- settings ---
RUN = "final"
WORK = "work/%s/" % RUN
FIG = "figures/"
DATASETS = ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]
NAMES = {"afm_height": "AFM height", "pfm_amplitude": "PFM amplitude", "topography": "Topography",
         "kpfm": "KPFM", "stem": "HAADF-STEM"}
EXAMPLES = {"afm_height": "cutoff", "pfm_amplitude": "lakes", "topography": "scan_lines",
            "kpfm": "blobs", "stem": "dropped_pixels"}
C_BASE = "#9aa5b1"
C_OURS = "#257de0"
C_TEXT = "#191919"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs(FIG, exist_ok=True)

# --- figure 1: one masked image per dataset, our fill and our uncertainty ---
fig, axes = plt.subplots(3, 5, figsize=(17, 10.4))
for j in range(len(DATASETS)):
    ds = DATASETS[j]
    man = json.load(open("data/%s_manifest.json" % ds))
    sid = [e["id"] for e in man if e["mask_kind"] == EXAMPLES[ds]][0]
    f = np.load(WORK + ds + "_full.npz")
    masked = f[sid + "__masked"]
    mean = f[sid + "__mean"]
    std = f[sid + "__std"]
    lo, hi = np.nanpercentile(masked, [1, 99])
    show = np.ma.masked_invalid(masked)
    axes[0, j].imshow(show, cmap="viridis", vmin=lo, vmax=hi)
    axes[0, j].set_facecolor("white")
    axes[1, j].imshow(mean, cmap="viridis", vmin=lo, vmax=hi)
    rng = np.nanmax(masked) - np.nanmin(masked)
    axes[2, j].imshow(std / rng, cmap="magma", vmin=0, vmax=np.percentile(std[std > 0] / rng, 99))
    axes[0, j].set_title("%s\n%s" % (NAMES[ds], EXAMPLES[ds].replace("_", " ")), color=C_TEXT, fontsize=12)
    for i in range(3):
        axes[i, j].set_xticks([])
        axes[i, j].set_yticks([])
axes[0, 0].set_ylabel("measured (white = missing)")
axes[1, 0].set_ylabel("our fill (mean)")
axes[2, 0].set_ylabel("our uncertainty (std / range)")
fig.tight_layout()
fig.savefig(FIG + "f1_examples.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# --- figure 2: official scores, baseline vs ours ---
base = json.load(open("results/scores_baseline.json"))
ours = json.load(open("results/scores_final.json"))
fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
x = np.arange(len(DATASETS))
for ax, metric, title in [(axes[0], "crps", "CRPS / range (lower is better)"),
                          (axes[1], "nrmse", "NRMSE (lower is better)")]:
    b = [base[d]["o"][metric] for d in DATASETS]
    o = [ours[d]["o"][metric] for d in DATASETS]
    ax.bar(x - 0.2, b, 0.38, color=C_BASE, label="harmonic fill + distance std (baseline)")
    ax.bar(x + 0.2, o, 0.38, color=C_OURS, label="self-calibrated kriging (ours)")
    for i in range(len(DATASETS)):
        ax.text(x[i] + 0.2, o[i], "%+.0f%%" % (100 * (o[i] / b[i] - 1)), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([NAMES[d] for d in DATASETS], rotation=20)
    ax.set_title(title, color=C_TEXT)
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
ax = axes[2]
b = [base[d]["o"]["coverage_90"] for d in DATASETS]
o = [ours[d]["o"]["coverage_90"] for d in DATASETS]
ax.axhline(0.9, color="k", ls="--", lw=1)
ax.plot(x, b, "o", color=C_BASE, ms=10, label="baseline")
ax.plot(x, o, "o", color=C_OURS, ms=10, label="ours")
ax.set_ylim(0.7, 1.0)
ax.set_xticks(x)
ax.set_xticklabels([NAMES[d] for d in DATASETS], rotation=20)
ax.set_title("Coverage of the 90 % interval (target 0.90)", color=C_TEXT)
ax.legend(frameon=False, fontsize=9)
fig.text(0.5, -0.06, "Official scoring server, hidden ground truth, all 122 images; per-mask-type averages.", ha="center", fontsize=10, color="#666666")
fig.tight_layout()
fig.savefig(FIG + "f2_scores.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# --- figure 3: calibration learned without ground truth (pseudo tasks on known pixels) ---
nominal = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
ax = axes[0]
ax.plot([0.45, 1], [0.45, 1], "k--", lw=1)
cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
for ds, col in zip(DATASETS, cols):
    p = np.load(WORK + ds + "_pseudo_z.npz")
    zz = np.concatenate([p[k] for k in p.files])
    cov = [np.mean(np.abs(zz) <= norm.ppf(0.5 + q / 2)) for q in nominal]
    ax.plot(nominal, cov, "-o", color=col, label=NAMES[ds])
ax.set_xlabel("stated coverage")
ax.set_ylabel("actual coverage on held-out known pixels")
ax.set_title("Reliability on pseudo-tasks (no ground truth used)", color=C_TEXT, fontsize=11)
ax.legend(frameon=False, fontsize=9)
ax = axes[1]
kinds = ["scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff"]
xb = np.arange(len(kinds))
for i, (ds, col) in enumerate(zip(DATASETS, cols)):
    vals = [ours[ds]["g"][k][2] for k in kinds]
    ax.plot(xb + (i - 2) * 0.08, vals, "o", color=col, ms=7, label=NAMES[ds])
ax.axhline(0.9, color="k", ls="--", lw=1)
ax.set_xticks(xb)
ax.set_xticklabels([k.replace("_", "\n") for k in kinds])
ax.set_ylim(0.7, 1.0)
ax.set_title("Coverage-90 per mask type (official server)", color=C_TEXT, fontsize=11)
fig.tight_layout()
fig.savefig(FIG + "f3_calibration.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print("figures written")

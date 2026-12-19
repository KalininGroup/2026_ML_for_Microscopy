"""Build the two figures used by the 2-page hackathon summary."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
VIS = ROOT / "output" / "visualisations"
DATA = ROOT / "output" / "results_data"

NAVY = "#0B3C49"
TEAL = "#008C99"
TEAL_DARK = "#00616E"
AMBER = "#D98A2B"
CORAL = "#B94A32"
GREY = "#7A8B91"
LIGHT = "#EEF5F6"
INK = "#24363C"

ms = json.loads((DATA / "multiseed_eval.json").read_text())
pa = json.loads((DATA / "multiseed_paired_analysis.json").read_text())
agg = ms["aggregates"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.edgecolor": "#CBD6DA",
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "figure.dpi": 220,
})

# ---------------------------------------------------------------- results figure
fig = plt.figure(figsize=(9.6, 3.15))
gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.32,
                      left=0.072, right=0.985, top=0.78, bottom=0.19)

ax = fig.add_subplot(gs[0, 0])
keys = ["prior", "active_cdf", "active_posterior", "fixed"]
labels = ["Prior\n(log only)", "CDF\nblend", "Bayesian\nupdate", "Fixed\nfields"]
cols = ["#A9BCC2", AMBER, TEAL, CORAL]
means = [agg[k]["mean_w1_nm"] for k in keys]
lo = [agg[k]["mean_w1_nm"] - agg[k]["ci95_nm"][0] for k in keys]
hi = [agg[k]["ci95_nm"][1] - agg[k]["mean_w1_nm"] for k in keys]
x = np.arange(len(keys))
bars = ax.bar(x, means, width=0.62, color=cols, edgecolor="none", zorder=3)
ax.errorbar(x, means, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.0,
            capsize=3.5, capthick=1.0, zorder=4)
ax.axhline(agg["prior"]["mean_w1_nm"], color=GREY, lw=0.9, ls=(0, (4, 3)), zorder=1)
for xi, m, k in zip(x, means, keys):
    top = agg[k]["ci95_nm"][1]
    ax.text(xi, top + 0.03, f"{m:.3f}", ha="center", va="bottom",
            fontsize=9.5, fontweight="bold", color=TEAL_DARK if k == "active_posterior" else INK)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8.5)
for tick, k in zip(ax.get_xticklabels(), keys):
    if k == "active_posterior":
        tick.set_fontweight("bold")
        tick.set_color(TEAL_DARK)
ax.set_ylim(0, 1.06)
ax.set_ylabel("Mean W1 (nm) — lower is better", fontsize=8.8)
ax.grid(axis="y", color="#E4EBED", linewidth=0.7, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

ax2 = fig.add_subplot(gs[0, 1])
pairs = [
    ("posterior_minus_prior", "Bayesian − prior", TEAL),
    ("cdf_minus_prior", "CDF − prior", AMBER),
    ("fixed_minus_prior", "Fixed − prior", CORAL),
]
ys = np.arange(len(pairs))[::-1]
ax2.axvline(0, color=NAVY, lw=1.0, zorder=2)
ax2.axvspan(-0.22, 0, color="#E4F2F3", zorder=0)
for y, (key, lab, c) in zip(ys, pairs):
    d = pa[key]
    m, (l, h) = d["mean_delta_nm"], d["ci95_nm"]
    ax2.plot([l, h], [y, y], color=c, lw=2.4, solid_capstyle="round", zorder=3)
    ax2.scatter([m], [y], s=48, color=c, edgecolor="white", linewidth=0.8, zorder=4)
    ax2.text(h + 0.025, y, f"{m:+.3f}  [{l:+.3f}, {h:+.3f}]", ha="left",
             va="center", fontsize=7.5, color=INK)
ax2.set_yticks(ys)
ax2.set_yticklabels([p[1] for p in pairs], fontsize=8.5)
for tick, p in zip(ax2.get_yticklabels(), pairs):
    if p[0] == "posterior_minus_prior":
        tick.set_fontweight("bold")
        tick.set_color(TEAL_DARK)
ax2.set_xlim(-0.18, 0.84)
ax2.set_ylim(-0.62, 2.60)
ax2.set_xlabel("Paired difference in W1 (nm); negative = better", fontsize=8.8)
ax2.grid(axis="x", color="#E4EBED", linewidth=0.7, zorder=0)
ax2.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax2.spines[s].set_visible(False)
ax2.text(-0.16, -0.57, "better", fontsize=7.3, color=TEAL_DARK, ha="left")
ax2.text(0.03, -0.57, "worse", fontsize=7.3, color=CORAL, ha="left")

fig.text(0.072, 0.955, "Protocol run: held-out error after 12 frames", ha="left",
         fontsize=10.5, fontweight="bold", color=NAVY)
fig.text(0.072, 0.895, "3 seeds × 25 evaluation specimens · 12 frames · bars = mean, whiskers = 95% CI",
         ha="left", fontsize=7.3, color=GREY)
fig.text(0.565, 0.955, "Paired change vs prior (95% CI)", ha="left",
         fontsize=10.5, fontweight="bold", color=NAVY)
fig.text(0.565, 0.895, "Specimen-level bootstrap over 25 specimens; negative = better",
         ha="left", fontsize=7.3, color=GREY)

fig.savefig(VIS / "summary_results.png", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- profile schematic
fig, ax = plt.subplots(figsize=(5.2, 3.15))
x = np.linspace(-6, 6, 900)

# Symmetric illustrative trace: dark wall bands with deepest point near the inner wall,
# a bright Fresnel fringe just outside each wall, and a brighter hollow core.
def bright_base(xx):
    return 0.78 + 0.12 * np.exp(-(xx / 1.1) ** 2)

def wall_band(xx):
    return (0.52 * np.exp(-0.5 * ((np.abs(xx) - 2.00) / 0.16) ** 2)
            + 0.28 * np.exp(-0.5 * ((np.abs(xx) - 2.30) / 0.15) ** 2))

def fresnel(xx):
    return 0.34 * np.exp(-0.5 * ((np.abs(xx) - 2.72) / 0.19) ** 2)

y = bright_base(x) - wall_band(x) + fresnel(x)
ax.plot(x, y, color=NAVY, lw=2.0, zorder=3)
ax.fill_between(x, 0, y, color=LIGHT, alpha=0.8, zorder=0)

for r, c in ((2.00, TEAL_DARK), (2.42, CORAL)):
    for s in (-1, 1):
        ax.axvline(s * r, color=c, ls=(0, (3, 2)), lw=1.1, zorder=2)
for r in (-2.72, 2.72):
    ax.axvspan(r - 0.18, r + 0.18, color="#FFE2A8", alpha=0.65, zorder=1)

ax.annotate("dark minimum\n= inner wall", xy=(-2.00, 0.36), xytext=(-5.55, 0.19),
            fontsize=7.6, color=TEAL_DARK, fontweight="bold", ha="left",
            arrowprops=dict(arrowstyle="-|>", color=TEAL_DARK, lw=1.0))
ax.annotate("outer wall edge\nnext to Fresnel fringe", xy=(2.42, 0.50), xytext=(2.95, 0.18),
            fontsize=7.6, color=CORAL, fontweight="bold", ha="left",
            arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=1.0))
ax.annotate("bright Fresnel fringe", xy=(2.72, 1.12), xytext=(0.35, 1.26),
            fontsize=7.4, color="#8A6416", ha="left",
            arrowprops=dict(arrowstyle="-|>", color="#B58A2E", lw=0.9))
ax.set_xlim(-6, 6)
ax.set_ylim(0.0, 1.42)
ax.set_yticks([])
ax.set_xlabel("Distance across the tube (nm)", fontsize=8.6)
ax.set_title("What the detector reads (illustrative profile)", loc="left",
             fontsize=9.8, fontweight="bold", color=NAVY, pad=8)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="x", labelsize=8)
ax.text(0.0, -0.22, "Schematic; the S3/S2 defocus check measured the same wall positions.",
        transform=ax.transAxes, fontsize=6.8, color=GREY)

fig.savefig(VIS / "summary_profile.png", facecolor="white", bbox_inches="tight")
plt.close(fig)
print("wrote summary_results.png and summary_profile.png")

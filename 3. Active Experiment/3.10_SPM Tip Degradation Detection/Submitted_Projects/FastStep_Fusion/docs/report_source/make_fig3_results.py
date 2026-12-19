# -*- coding: utf-8 -*-
"""Figure 3 — validation results (corrected five-class F1).

Panel a: three headline gains on the 50-scan validation split (official baseline
vs our detector).  Panel b: per-class F1 for clean + the four damage classes.

All per-class values are READ from the official scoring JSON
(data/official_results.json -> val.f1_by_class, val.per_class) and checked
against its own confusion matrix.  Nothing is hand-typed.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

import style as S

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
o = json.loads((DATA / "official_results.json").read_text(encoding="utf-8"))
rep = json.loads((DATA / "report_data.json").read_text(encoding="utf-8"))

# ------------------------------------------------------------------ official values
ov = o["val"]
f1 = np.asarray(ov["f1_by_class"], dtype=float)
per = ov["per_class"]
assert f1.shape == (5,), f1.shape
assert [p["cls"] for p in per] == [1, 2, 3, 4], per
assert [p["n"] for p in per] == [10, 10, 10, 10]
C = np.asarray(ov["confusion_true_by_predicted"], dtype=float)
assert C.shape == (5, 5)
f1_from_cm = np.array([
    2 * C[k, k] / (2 * C[k, k] + (C[:, k].sum() - C[k, k]) + (C[k, :].sum() - C[k, k]))
    for k in range(5)
])
assert np.allclose(f1, f1_from_cm, atol=1e-12), (f1, f1_from_cm)
# the order is [clean, blunting, fracture, double tip, debris]
NAMES = ["Clean", "Blunting", "Fracture", "Double tip", "Debris"]
assert [round(float(x), 2) for x in f1] == [0.67, 0.74, 0.67, 0.42, 0.71], [round(float(x), 2) for x in f1]
valid_by_class = [int(p["valid"]) for p in per]
assert valid_by_class == [7, 9, 7, 8], valid_by_class
clean_correct = int(C[0, 0])
assert clean_correct == 8
SUBS = [f"{clean_correct}/10 correct"] + [f"{v}/10 valid" for v in valid_by_class]

base = rep["systems"]["baseline"]["agg"]
ours = rep["systems"]["ours"]["agg"]
# cross-check the recomputed aggregates against the official JSON
assert ours["trigger_outcomes_degraded"]["valid"] == ov["valid"] == 31
assert ours["latency_lines"]["median"] == ov["latency_median"] == 1.0
assert abs(ours["macro_f1"] - ov["macro_f1"]) < 1e-9
assert base["trigger_outcomes_degraded"]["valid"] == 16
assert base["latency_lines"]["median"] == 184.0
assert abs(base["macro_f1"] - 0.2514112554112554) < 1e-9
assert abs(ours["macro_f1"] - float(np.mean(f1))) < 1e-9

# rows of panel a: (label, sublabel, baseline value, ours value, formatted labels, xscale)
ROWS = [
    ("Valid detections", "of 40 degraded scans",
     base["trigger_outcomes_degraded"]["valid"], ours["trigger_outcomes_degraded"]["valid"],
     "16", "31", "linear", (0, 40), [0, 10, 20, 30, 40]),
    ("Median latency", "scan lines after onset",
     base["latency_lines"]["median"], ours["latency_lines"]["median"],
     "184", "1.0", "log", (0.75, 420), [1, 10, 100]),
    ("Macro-F1", "five classes",
     base["macro_f1"], ours["macro_f1"],
     "0.251", "0.639", "linear", (0, 0.85), [0, 0.2, 0.4, 0.6, 0.8]),
]

S.setup()
FW, FH = 7.34, 2.62
fig = plt.figure(figsize=(FW, FH), dpi=300)

# overlay axes in inches for headers, row labels and the legend
axf = fig.add_axes([0, 0, 1, 1])
axf.set_xlim(0, FW)
axf.set_ylim(0, FH)
axf.axis("off")


def rect(left, bottom, w, h):
    return fig.add_axes([left / FW, bottom / FH, w / FW, h / FH])


# =================================================================== headers
HDR_Y = 2.545
axf.text(0.02, HDR_Y, "a", fontsize=10.8, fontweight="bold", color=S.AMBER, va="top")
axf.text(0.27, HDR_Y, "Three headline gains", fontsize=9.4, fontweight="bold", color=S.INK, va="top")
axf.text(3.88, HDR_Y, "b", fontsize=10.8, fontweight="bold", color=S.AMBER, va="top")
axf.text(4.13, HDR_Y, "Per-class F1 on validation", fontsize=9.4, fontweight="bold", color=S.INK, va="top")
axf.text(7.22, HDR_Y - 0.015, "10 scans per class", fontsize=7.6, color=S.SLATE, ha="right", va="top")

# =================================================================== panel a
A_LAB_R = 1.19
A_X0, A_XW = 1.30, 2.12
CENTERS = [2.08, 1.39, 0.70]
AH = 0.36

for (label, sub, vb, vo, tb, to, scale, xlim, ticks), cy in zip(ROWS, CENTERS):
    ax = rect(A_X0, cy - AH / 2, A_XW, AH)
    if scale == "log":
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.minorticks_off()
    else:
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks)
    ax.set_ylim(-0.62, 0.80)
    ax.set_yticks([])
    ax.grid(axis="x", color=S.RULE, lw=0.55, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(S.RULE)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(axis="x", labelsize=7.2, length=2.2, width=0.6, pad=2.0, colors=S.SLATE)

    # dumbbell: baseline -> ours
    ax.plot([vb, vo], [0, 0], color=S.AMBER_LIGHT, lw=4.2, solid_capstyle="round", zorder=2)
    ax.scatter([vb], [0], s=58, color=S.C_BASE, edgecolor="white", linewidth=0.9, zorder=5)
    ax.scatter([vo], [0], s=72, color=S.C_OURS, edgecolor="white", linewidth=1.0, zorder=6)

    # value labels (baseline slate, ours amber-dark bold)
    if scale == "log":
        ax.text(vb * 1.28, 0.46, tb, fontsize=8.2, fontweight="bold", color=S.SLATE,
                ha="right", va="bottom", zorder=7)
        ax.text(vo * 1.28, 0.46, to, fontsize=9.2, fontweight="bold", color=S.AMBER_DARK,
                ha="left", va="bottom", zorder=7)
    else:
        ax.text(vb, 0.46, tb, fontsize=8.2, fontweight="bold", color=S.SLATE,
                ha="center", va="bottom", zorder=7)
        ax.text(vo, 0.46, to, fontsize=9.2, fontweight="bold", color=S.AMBER_DARK,
                ha="center", va="bottom", zorder=7)

    # row label in the left margin
    axf.text(A_LAB_R, cy + 0.085, label, fontsize=8.8, fontweight="bold", color=S.INK,
             ha="right", va="center")
    axf.text(A_LAB_R, cy - 0.095, sub, fontsize=7.2, color=S.SLATE, ha="right", va="center")

# legend at the bottom of panel a
leg_y = 0.155
axf.add_patch(plt.Circle((0.36, leg_y), 0.045, color=S.C_BASE, transform=axf.transData, zorder=5))
axf.text(0.44, leg_y, "official baseline", fontsize=7.6, color=S.SLATE, va="center", ha="left")
axf.add_patch(plt.Circle((1.70, leg_y), 0.045, color=S.C_OURS, transform=axf.transData, zorder=5))
axf.text(1.78, leg_y, "our detector", fontsize=7.6, color=S.INK, va="center", ha="left")

# =================================================================== panel b
B_X0, B_XW = 4.20, 3.02
B_B, B_H = 0.80, 1.50
axb = rect(B_X0, B_B, B_XW, B_H)
x = np.arange(5)
colors = [S.SLATE, S.C_OURS, S.C_OURS, S.C_WEAK, S.C_OURS]
edge = ["none", "none", "none", "none", "none"]
vcols = [S.INK, S.AMBER_DARK, S.AMBER_DARK, S.C_WEAK, S.AMBER_DARK]
bars = axb.bar(x, f1, width=0.64, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
for xi, v, vc in zip(x, f1, vcols):
    axb.text(xi, v + 0.028, f"{v:.2f}", fontsize=9.2, fontweight="bold", color=vc,
             ha="center", va="bottom", zorder=6)

axb.set_xlim(-0.62, 4.62)
axb.set_ylim(0, 0.93)
axb.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
axb.set_xticks([])
axb.grid(axis="y", color=S.RULE, lw=0.55, alpha=0.9, zorder=0)
axb.set_axisbelow(True)
for sp in ("top", "right"):
    axb.spines[sp].set_visible(False)
axb.spines["left"].set_color(S.RULE)
axb.spines["bottom"].set_color(S.INK)
axb.spines["bottom"].set_linewidth(0.8)
axb.tick_params(axis="y", labelsize=7.2, length=2.2, width=0.6, pad=2.2, colors=S.SLATE)

for xi, nm, sb in zip(x, NAMES, SUBS):
    axb.text(xi, -0.072, nm, fontsize=8.2, fontweight="bold", color=S.INK,
             ha="center", va="top", clip_on=False)
    axb.text(xi, -0.185, sb, fontsize=7.1, color=S.SLATE, ha="center", va="top", clip_on=False)

S.save(fig, "fig3_results")
print("saved fig3_results.png")
print("per-class F1 (clean, blunting, fracture, double tip, debris):",
      [round(float(v), 4) for v in f1], "->", [f"{v:.2f}" for v in f1])
print("per-class valid:", valid_by_class, "clean correct:", clean_correct)

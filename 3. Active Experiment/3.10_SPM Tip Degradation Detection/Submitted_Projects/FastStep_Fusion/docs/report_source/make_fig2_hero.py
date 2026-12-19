# -*- coding: utf-8 -*-
"""Figure 2 (page-1 hero) — real streaming scan val_029 (abrupt fracture, y0 = 185).

Top: raw trace rows 130-320 and their row mean, showing the +3.7 nm fracture step.
Bottom: online degradation probability p_deg(y) of our detector (alarm at 185,
0 lines late) and the official baseline (alarm at 256, +71 lines late).
Every number is recomputed from the saved run arrays and asserted.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style as S

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
facts = json.loads((DATA / "figure_facts.json").read_text(encoding="utf-8"))
z = np.load(DATA / "examples_small.npz")
rep = json.loads((DATA / "report_data.json").read_text(encoding="utf-8"))

TAU_B = rep["tau"]["baseline"]
TAU_O = rep["tau"]["ours"]
H = facts["hero"]
assert (H["onset"], H["ours_trigger"], H["baseline_trigger"]) == (185, 185, 256)
assert H["ours_latency"] == 0 and H["baseline_latency"] == 71

sid = "scan_val_029"
trace = z[f"{sid}__trace_130_320"].astype(float)
p_ours = z[f"{sid}__p_ours"].astype(float)
p_base = z[f"{sid}__p_baseline"].astype(float)
Y0, Y1 = 130, 320
rows = np.arange(Y0, Y1)
row_mean = trace.mean(axis=1)


def first(a, t):
    h = np.flatnonzero(a >= t)
    return int(h[0]) if h.size else -1


assert first(p_ours, TAU_O) == 185 and first(p_base, TAU_B) == 256
p_ours_on = float(p_ours[185])
p_base_on = float(p_base[256])
step = float(row_mean[185 - Y0] - row_mean[184 - Y0])
assert abs(p_ours_on - H["p_ours_at_trigger"]) < 1e-6
assert abs(p_base_on - H["p_baseline_at_trigger"]) < 1e-6
assert abs(step - H["row_mean_step_nm"]) < 0.02

S.setup()
FW, FH = 7.34, 2.96
fig = plt.figure(figsize=(FW, FH), dpi=300)


def ax_rect(left_in, bottom_in, w_in, h_in):
    return fig.add_axes([left_in / FW, bottom_in / FH, w_in / FW, h_in / FH])


# =================================================================== panel a
ax0 = ax_rect(0.44, 2.03, 4.42, 0.76)
sub = trace
vmin, vmax = -4.5, 18.5
im = ax0.imshow(sub, origin="upper", extent=(0, 1024, Y1, Y0), aspect="auto",
               cmap=S.TOPO_CMAP, vmin=vmin, vmax=vmax, interpolation="nearest")
ax0.set_xlim(0, 1024)
ax0.set_ylim(Y1, Y0)
ax0.set_yticks([140, 180, 220, 260, 300])
ax0.set_xticks([0, 256, 512, 768, 1024])
ax0.set_xlabel("pixel x", fontsize=7.6, labelpad=1.8)
ax0.set_ylabel("scan line  y", fontsize=8.0, labelpad=2.5)
ax0.tick_params(axis="x", labelsize=7.2)
ax0.tick_params(axis="y", labelsize=7.2)
for sp in ax0.spines.values():
    sp.set_visible(True)
    sp.set_color(S.RULE)
    sp.set_linewidth(0.7)

# onset line (= our alarm) and baseline alarm line
ax0.axhline(H["onset"], color="white", lw=3.2, ls=(0, (5, 2)), alpha=0.95, zorder=5)
ax0.axhline(H["onset"], color=S.AMBER, lw=1.9, ls=(0, (5, 2)), zorder=6)
ax0.axhline(H["baseline_trigger"], color="white", lw=2.8, ls=(0, (1.3, 1.8)), alpha=0.95, zorder=5)
ax0.axhline(H["baseline_trigger"], color=S.SLATE, lw=1.5, ls=(0, (1.3, 1.8)), zorder=6)

box = dict(boxstyle="round,pad=0.24,rounding_size=0.35", fc="white", ec="none", alpha=0.93)
ax0.text(1014, H["onset"] - 4.5,
         f"fracture at line {H['onset']} — our detector alarms on this line",
         ha="right", va="bottom", fontsize=8.0, color=S.AMBER_DARK, fontweight="bold",
         bbox=box, zorder=9)
ax0.text(1014, H["baseline_trigger"] + 5.0,
         f"official baseline alarms at line {H['baseline_trigger']}  (+{H['baseline_latency']} lines)",
         ha="right", va="top", fontsize=8.0, color=S.SLATE, fontweight="bold",
         bbox=box, zorder=9)

# row-mean profile (same vertical axis as the image)
axp = ax_rect(5.14, 2.03, 2.06, 0.76)
axp.plot(row_mean, rows, color=S.INK, lw=1.5, zorder=4)
axp.axhline(H["onset"], color=S.AMBER, lw=1.0, ls=(0, (4, 2)), alpha=0.9, zorder=1)
axp.scatter([row_mean[185 - Y0]], [185], s=20, color=S.AMBER, edgecolor="white",
            linewidth=0.8, zorder=6)
axp.set_ylim(Y1, Y0)
axp.set_xlim(5.5, 18.5)
axp.set_xticks([6, 10, 14, 18])
axp.set_yticks([140, 180, 220, 260, 300])
axp.set_yticklabels([])
axp.set_xlabel("row mean (nm)", fontsize=7.6, labelpad=1.8)
axp.grid(axis="x", color=S.RULE, lw=0.5, alpha=0.9, zorder=0)
axp.set_axisbelow(True)
axp.tick_params(axis="x", labelsize=7.2)
axp.tick_params(axis="y", length=2.0)
axp.annotate(f"step +{step:.1f} nm", xy=(float(row_mean[185 - Y0]), 187.5),
             xytext=(18.0, 160), fontsize=7.8, fontweight="bold", color=S.AMBER_DARK,
             ha="right", va="center",
             arrowprops=dict(arrowstyle="-", color=S.AMBER_DARK, lw=0.8, shrinkA=1, shrinkB=4),
             zorder=9)

# panel-a header
fig.text(0.44 / FW, 2.935 / FH, "a", fontsize=10.6, fontweight="bold", color=S.AMBER, va="top")
fig.text(0.68 / FW, 2.935 / FH, "Raw trace rows, lines 130–320", fontsize=9.4,
         fontweight="bold", color=S.INK, va="top")
fig.text(7.20 / FW, 2.930 / FH, "val_029  ·  fracture  ·  1 nm px⁻¹", fontsize=8.0,
         color=S.SLATE, ha="right", va="top")

# =================================================================== panel b
ax = ax_rect(0.44, 0.34, 6.76, 1.20)
x = np.arange(1024)
ax.axvspan(H["onset"], H["baseline_trigger"], color=S.SLATE, alpha=0.085, lw=0, zorder=0)

ax.plot(x, p_base, color=S.C_BASE, lw=1.7, ls=(0, (4.4, 2.0)), zorder=3)
ax.plot(x, p_ours, color=S.C_OURS, lw=2.5, zorder=4)

ax.axhline(TAU_B, color=S.C_BASE, lw=0.85, ls=(0, (1.3, 2.0)), zorder=1)
ax.axhline(TAU_O, color=S.AMBER_DARK, lw=0.85, ls=(0, (1.3, 2.0)), zorder=1)
ax.axvline(H["onset"], color=S.INK, lw=0.85, alpha=0.55, zorder=2)
ax.axvline(H["baseline_trigger"], color=S.C_BASE, lw=0.85, ls=(0, (2.2, 1.8)), alpha=0.9, zorder=2)

ax.scatter([H["baseline_trigger"]], [p_base_on], s=34, color=S.C_BASE, edgecolor="white",
           linewidth=0.9, zorder=8)
ax.scatter([H["ours_trigger"]], [p_ours_on], s=40, color=S.C_OURS, edgecolor="white",
           linewidth=0.95, zorder=9)

# threshold labels at the left end of the empty left region
ax.text(102, TAU_B + 0.022, "τ = 0.500", fontsize=7.6, color=S.SLATE, ha="left", va="bottom")
ax.text(102, TAU_O - 0.020, "τ = 0.199", fontsize=7.6, color=S.AMBER_DARK, ha="left", va="top")

# onset label at the top of the vertical line
ax.text(H["onset"] + 3.0, 1.135, f"onset  $y_0$ = {H['onset']}", fontsize=7.8, fontweight="bold",
        color=S.INK, ha="left", va="top")

# direct callouts
ax.annotate(f"our detector: line {H['ours_trigger']}\n{H['ours_latency']} lines late · p = {p_ours_on:.2f}",
            xy=(H["ours_trigger"], p_ours_on), xytext=(198, 0.575),
            fontsize=8.3, color=S.AMBER_DARK, fontweight="bold", ha="left", va="bottom",
            arrowprops=dict(arrowstyle="-", color=S.AMBER_DARK, lw=0.85, shrinkA=2, shrinkB=4),
            zorder=12)
ax.annotate(f"official baseline: line {H['baseline_trigger']}\n+{H['baseline_latency']} lines late · p = {p_base_on:.2f}",
            xy=(H["baseline_trigger"], p_base_on), xytext=(262, 0.585),
            fontsize=8.3, color=S.SLATE, fontweight="bold", ha="left", va="bottom",
            arrowprops=dict(arrowstyle="-", color=S.SLATE, lw=0.85, shrinkA=2, shrinkB=4),
            zorder=12)

# 71-line gap arrow
ax.annotate("", xy=(H["baseline_trigger"], 0.075), xytext=(H["onset"], 0.075),
            arrowprops=dict(arrowstyle="<->", color=S.SLATE, lw=1.0, mutation_scale=7.5), zorder=7)
ax.text((H["onset"] + H["baseline_trigger"]) / 2, 0.098, f"{H['baseline_latency']} lines earlier",
        fontsize=7.9, color=S.SLATE, ha="center", va="bottom", fontweight="bold")

# legend top-left
handles = [
    Line2D([0], [0], color=S.C_OURS, lw=2.5, label="our detector"),
    Line2D([0], [0], color=S.C_BASE, lw=1.7, ls=(0, (4.4, 2.0)), label="official baseline"),
]
leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.004, 1.015), ncol=1,
                handlelength=1.9, handletextpad=0.55, labelspacing=0.32, borderaxespad=0.0,
                fontsize=8.2)
leg.set_zorder(20)

ax.set_xlim(100, 340)
ax.set_ylim(0, 1.16)
ax.set_xticks([100, 140, 180, 220, 260, 300, 340])
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("scan line  y  (rows arrive one at a time; the detector sees only rows 0 … y)",
              fontsize=8.0, labelpad=2.2)
ax.set_ylabel("degradation probability  $p_{\\mathrm{deg}}(y)$", fontsize=8.4, labelpad=3.0)
ax.grid(axis="y", color=S.RULE, lw=0.5, alpha=0.85, zorder=0)
ax.set_axisbelow(True)
ax.tick_params(axis="both", labelsize=7.4)

# panel-b header
fig.text(0.44 / FW, 1.605 / FH, "b", fontsize=10.6, fontweight="bold", color=S.AMBER, va="bottom")
fig.text(0.68 / FW, 1.605 / FH, "Online degradation probability  $p_{\\mathrm{deg}}(y)$  — our detector alarms on the damaged line",
         fontsize=9.2, fontweight="bold", color=S.INK, va="bottom")

S.save(fig, "fig2_hero_val029")
print(f"saved fig2_hero_val029.png | triggers ours={H['ours_trigger']} base={H['baseline_trigger']} | "
      f"p(185)={p_ours_on:.4f} p(256)={p_base_on:.4f} | step={step:.2f} nm")

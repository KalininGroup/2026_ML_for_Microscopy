# -*- coding: utf-8 -*-
"""Figure 4 — reconstruction and honest failure.

(a) Reconstructed tip radius vs truth on val_021 (gradual blunting).
(b) Deconvolved surface vs truth on val_040 (fracture, bacterial surface).
(c) The two clean validation scans that false-alarm: val_001 and val_024.

All RMSEs, trigger lines and peaks are recomputed from the saved arrays and
asserted against data/figure_facts.json.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import style as S

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
facts = json.loads((DATA / "figure_facts.json").read_text(encoding="utf-8"))
rep = json.loads((DATA / "report_data.json").read_text(encoding="utf-8"))
z = np.load(DATA / "examples_small.npz")

TAU = rep["tau"]["ours"]
assert TAU == 0.19943460553660383
rf = facts["radius"]
sf = facts["surface"]
cf = facts["clean_fa"]
assert abs(rf["scan_val_021"]["rmse_ours_nm"] - 0.8854134) < 1e-6
assert abs(rf["scan_val_021"]["rmse_baseline_nm"] - 1.460015) < 1e-6
assert abs(sf["rmse_nm"] - 1.4788668) < 1e-6
assert abs(sf["pearson_r"] - 0.9975742) < 1e-6
assert cf == {"val_001_trigger": 168, "val_024_trigger": 273}


def first(a, t):
    h = np.flatnonzero(a >= t)
    return int(h[0]) if h.size else -1


p1 = z["scan_val_001__p_ours"].astype(float)
p2 = z["scan_val_024__p_ours"].astype(float)
assert first(p1, TAU) == 168 and first(p2, TAU) == 273
assert int(p1.argmax()) == 474 and abs(float(p1.max()) - 0.9000) < 5e-4
assert int(p2.argmax()) == 514 and abs(float(p2.max()) - 0.4302) < 5e-4

S.setup()
FW, FH = 7.34, 2.14
fig = plt.figure(figsize=(FW, FH), dpi=300)

axf = fig.add_axes([0, 0, 1, 1])
axf.set_xlim(0, FW)
axf.set_ylim(0, FH)
axf.axis("off")


def rect(left, bottom, w, h):
    return fig.add_axes([left / FW, bottom / FH, w / FW, h / FH])


HDR_Y = 2.105
axf.text(0.02, HDR_Y, "a", fontsize=10.8, fontweight="bold", color=S.AMBER, va="top")
axf.text(0.26, HDR_Y, "Radius — val_021 (blunting)", fontsize=9.2, fontweight="bold", color=S.INK, va="top")
axf.text(2.52, HDR_Y, "b", fontsize=10.8, fontweight="bold", color=S.AMBER, va="top")
axf.text(2.76, HDR_Y, "Surface — val_040 (fracture)", fontsize=9.2, fontweight="bold", color=S.INK, va="top")
axf.text(4.56, HDR_Y, "c", fontsize=10.8, fontweight="bold", color=S.AMBER, va="top")
axf.text(4.80, HDR_Y, "Clean false alarms — val_001, val_024", fontsize=9.2, fontweight="bold",
         color=S.INK, va="top")

# =================================================================== (a) radius
axa = rect(0.42, 0.52, 1.86, 1.27)
sid = "scan_val_021"
o21 = rf[sid]["onset"]
rt = z[f"{sid}__truth_R"].astype(float)
ro = z[f"{sid}__rad_ours"].astype(float)
rb = z[f"{sid}__rad_baseline"].astype(float)
x = np.arange(1024)
m = x >= 790
axa.axvline(o21, color=S.INK, lw=0.7, ls=(0, (2.0, 2.0)), alpha=0.55, zorder=1)
h_truth, = axa.plot(x[m], rt[m], color=S.INK, lw=1.7, zorder=4, label="truth")
h_ours, = axa.plot(x[m], ro[m], color=S.C_OURS, lw=2.3, zorder=5, label="our estimate")
h_base, = axa.plot(x[m], rb[m], color=S.C_BASE, lw=1.5, ls=(0, (4.0, 2.0)), zorder=3,
                   label="official baseline")
axa.set_xlim(790, 1023)
axa.set_ylim(0, 27.5)
axa.set_xticks([800, 850, 900, 950, 1000])
axa.set_yticks([0, 5, 10, 15, 20, 25])
axa.set_xlabel("scan line  y", fontsize=7.8, labelpad=2.0)
axa.set_ylabel("tip radius (nm)", fontsize=7.8, labelpad=2.5)
axa.grid(axis="y", color=S.RULE, lw=0.5, alpha=0.85, zorder=0)
axa.set_axisbelow(True)
axa.tick_params(labelsize=7.2, length=2.2, pad=2.0)
axa.text(o21 + 7, 0.30, f"onset {o21}", fontsize=6.9, color=S.SLATE, ha="left", va="bottom",
         zorder=8)
axa.text(802, 26.8, f"RMSE {rf[sid]['rmse_ours_nm']:.2f} nm\nbaseline {rf[sid]['rmse_baseline_nm']:.2f} nm",
         fontsize=7.3, color=S.INK, fontweight="bold", ha="left", va="top", zorder=10,
         bbox=dict(boxstyle="round,pad=0.26,rounding_size=0.3", fc="white", ec=S.RULE, lw=0.45, alpha=0.95))
leg = axa.legend(handles=[h_truth, h_ours, h_base], loc="lower right", bbox_to_anchor=(0.995, 0.02),
                 fontsize=7.0, handlelength=1.8, handletextpad=0.45, labelspacing=0.3,
                 borderaxespad=0.0, borderpad=0.2)
leg.set_zorder(15)

# =================================================================== (b) surface
s0, s1 = sf["onset"], 1024
st = z["scan_val_040__surf_truth_sub"].astype(float)
so = z["scan_val_040__surf_ours_sub"].astype(float)
vmin, vmax = [float(v) for v in z["scan_val_040__surf_range"]]
ax1 = rect(2.57, 0.79, 0.85, 1.00)
ax2 = rect(3.49, 0.79, 0.85, 1.00)
for axx, arr in [(ax1, st), (ax2, so)]:
    axx.imshow(arr, origin="upper", cmap=S.TOPO_CMAP, vmin=vmin, vmax=vmax, aspect="auto",
               interpolation="bilinear")
    axx.set_xticks([])
    axx.set_yticks([])
    for sp in axx.spines.values():
        sp.set_visible(True)
        sp.set_color(S.RULE)
        sp.set_linewidth(0.5)
ax1.text(0.5, 1.04, "truth", transform=ax1.transAxes, ha="center", va="bottom", fontsize=7.8,
         fontweight="bold", color=S.SLATE)
ax2.text(0.5, 1.04, "our reconstruction", transform=ax2.transAxes, ha="center", va="bottom",
         fontsize=7.8, fontweight="bold", color=S.AMBER_DARK)
axf.text(3.455, 0.640, f"RMSE {sf['rmse_nm']:.2f} nm  ·  r = {sf['pearson_r']:.3f}",
         fontsize=7.9, fontweight="bold", color=S.INK, ha="center", va="center")
axf.text(3.455, 0.520, f"val_040  ·  onset {sf['onset']}  ·  5 nm px⁻¹  ·  0–100 nm",
         fontsize=7.0, color=S.SLATE, ha="center", va="center")

# =================================================================== (c) clean false alarms
axc = rect(5.02, 0.52, 2.20, 1.27)
axc.plot(x, p1, color=S.CRIMSON, lw=1.65, zorder=4, label="val_001")
axc.plot(x, p2, color=S.INK_SOFT, lw=1.4, ls=(0, (3.4, 1.8)), zorder=3, label="val_024")
axc.axhline(TAU, color=S.INK, lw=0.8, ls=(0, (1.3, 2.0)), zorder=1)
axc.text(8, TAU + 0.022, "τ = 0.199", fontsize=7.2, color=S.INK, ha="left", va="bottom", zorder=8)

# alarm markers
y1, y2 = float(p1[168]), float(p2[273])
axc.scatter([168], [y1], s=30, color=S.CRIMSON, edgecolor="white", linewidth=0.8, zorder=8)
axc.scatter([273], [y2], s=30, color=S.INK_SOFT, edgecolor="white", linewidth=0.8, zorder=8)
axc.plot([168, 168], [0, y1], color=S.CRIMSON, lw=0.75, ls=(0, (2.0, 1.7)), alpha=0.8, zorder=2)
axc.plot([273, 273], [0, y2], color=S.INK_SOFT, lw=0.75, ls=(0, (2.0, 1.7)), alpha=0.8, zorder=2)

axc.annotate("alarm 168", xy=(168, y1), xytext=(186, 0.485),
             fontsize=7.5, color=S.CRIMSON, fontweight="bold", ha="left", va="bottom",
             arrowprops=dict(arrowstyle="-", color=S.CRIMSON, lw=0.75, shrinkA=2, shrinkB=3),
             zorder=12)
axc.annotate("alarm 273", xy=(273, y2), xytext=(352, 0.655),
             fontsize=7.5, color=S.INK_SOFT, fontweight="bold", ha="right", va="bottom",
             arrowprops=dict(arrowstyle="-", color=S.INK_SOFT, lw=0.75, shrinkA=2, shrinkB=3),
             zorder=12)
axc.annotate("peak 0.90 @ 474", xy=(474, float(p1[474])), xytext=(494, 0.925),
             fontsize=7.2, color=S.CRIMSON, fontweight="bold", ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color=S.CRIMSON, lw=0.7, shrinkA=1, shrinkB=3),
             zorder=12)

legc = axc.legend(loc="upper left", bbox_to_anchor=(0.008, 1.01), fontsize=7.4, handlelength=1.9,
                  handletextpad=0.45, labelspacing=0.32, borderaxespad=0.0)
legc.set_zorder(20)

axc.set_xlim(0, 1024)
axc.set_ylim(0, 1.075)
axc.set_xticks([0, 256, 512, 768, 1023])
axc.set_xticklabels(["0", "256", "512", "768", "1023"])
axc.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axc.set_xlabel("scan line  y", fontsize=7.8, labelpad=2.0)
axc.set_ylabel("$p_{\\mathrm{deg}}(y)$", fontsize=8.6, labelpad=3.0)
axc.grid(axis="y", color=S.RULE, lw=0.5, alpha=0.85, zorder=0)
axc.set_axisbelow(True)
axc.tick_params(labelsize=7.2, length=2.2, pad=2.0)

S.save(fig, "fig4_recon_failure")
print("saved fig4_recon_failure.png")
print("radius val_021 rmse ours/base:", rf[sid]["rmse_ours_nm"], rf[sid]["rmse_baseline_nm"])
print("surface val_040 rmse/r:", sf["rmse_nm"], sf["pearson_r"])
print("FA lines:", first(p1, TAU), first(p2, TAU), "p at line:", y1, y2, "peaks:", p1.max(), 474, p2.max(), 514)

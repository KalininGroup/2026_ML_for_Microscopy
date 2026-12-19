# -*- coding: utf-8 -*-
"""Figure 1 — method at a glance: four causal evidence streams -> shared
exceedance -> calibrated probability -> damage classifier -> reconstruction.

The fusion equations are typeset with matplotlib mathtext (STIX), faithful to
docs/DETAILED_RESULTS.md section 7 (Fusion2) and the constants embedded in the
official scoring run.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

import style as S

HERE = Path(__file__).resolve().parent
FW, FH = 7.34, 2.28

# constants from the official scoring run (checked against the official JSON)
TAU_M, TAU_P = 0.9752239584922792, 0.45550024509429937
TAU_E = 1.0154256233657182
S0, G0, B0 = 7.390645734881858, 3.5, 0.7895214406122943
SCALE = 0.19640493833660347
TAU = 0.19943460553660383
assert abs(TAU_E * SCALE - TAU) < 1e-8   # offline vs embedded tau differ by 1.4e-9
assert round(TAU_M, 4) == 0.9752 and round(TAU_P, 4) == 0.4555 and round(TAU_E, 4) == 1.0154
assert round(S0, 4) == 7.3906 and round(G0, 1) == 3.5 and round(B0, 4) == 0.7895

S.setup()
fig = plt.figure(figsize=(FW, FH), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, FW)
ax.set_ylim(0, FH)
ax.axis("off")


def box(x, y, w, h, fc=S.PANEL, ec=S.RULE, lw=0.9, r=0.07, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, zorder=z)
    ax.add_patch(p)
    return p


def arrow(x1, y1, x2, y2, color=S.SLATE, lw=1.2, ms=7.0, z=6):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms,
                        lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=z,
                        joinstyle="miter", capstyle="butt")
    ax.add_patch(a)


# =================================================================== streams
CH_X, CH_W, CH_H, CH_GAP, CH_Y0 = 0.02, 2.06, 0.375, 0.065, 0.47
streams = [
    ("Morphology", "tip-shape features → tree ensemble", "#3A424E"),
    ("Step physics", "row-profile change detector (0–1 line)", S.CYAN),
    ("Row sequence", "small sequence net on recent rows", S.CYAN_DARK),
    ("Double tip", "cross-row correlation detector", "#5C6675"),
]
top = CH_Y0 + 4 * CH_H + 3 * CH_GAP
centers = []
for i, (title, sub, bar) in enumerate(streams):          # top to bottom
    y = CH_Y0 + (3 - i) * (CH_H + CH_GAP)
    cy = y + CH_H / 2
    centers.append(cy)
    box(CH_X, y, CH_W, CH_H, fc=S.PANEL, ec=S.RULE, lw=0.8, r=0.06)
    ax.add_patch(FancyBboxPatch((CH_X + 0.045, y + 0.05), 0.05, CH_H - 0.10,
                                boxstyle="round,pad=0,rounding_size=0.025",
                                fc=bar, ec="none", zorder=4))
    ax.text(CH_X + 0.19, y + 0.245, title, fontsize=8.8, fontweight="bold", color=S.INK,
            va="center", ha="left", zorder=5)
    ax.text(CH_X + 0.19, y + 0.115, sub, fontsize=7.3, color=S.SLATE, va="center",
            ha="left", zorder=5)

# bus -> exceedance box
BUS_X = 2.19
for cy in centers:
    ax.plot([CH_X + CH_W, BUS_X], [cy, cy], color=S.SLATE, lw=1.1, zorder=1,
            solid_capstyle="butt")
ax.plot([BUS_X, BUS_X], [centers[-1], centers[0]], color=S.SLATE, lw=1.1, zorder=1,
        solid_capstyle="butt")
BOX_X, BOX_W = 2.33, 2.86
mid = (CH_Y0 + top) / 2
arrow(BUS_X, mid, BOX_X, mid, color=S.SLATE, lw=1.4, ms=8.0)

# =================================================================== shared exceedance
box(BOX_X, CH_Y0, BOX_W, top - CH_Y0, fc="#FDF8EE", ec=S.AMBER, lw=1.25, r=0.08)
IN_X = BOX_X + 0.13
IN_R = BOX_X + BOX_W - 0.13
ax.text(IN_X, 2.040, "Shared exceedance", fontsize=9.6, fontweight="bold",
        color=S.AMBER_DARK, va="center", ha="left", zorder=5)
ax.text(IN_X, 1.915, "each stream on its clean-scan scale, then one maximum",
        fontsize=7.15, color="#8A5A14", va="center", ha="left", zorder=5)
ax.plot([IN_X, IN_R], [1.845, 1.845], color="#E8D2AB", lw=0.75, zorder=5)

EQ_Y = [1.740, 1.520, 1.300, 1.080, 0.860]
eqs = [
    r"$e_{\mathrm{base}}(y)=\max\left(p_{\mathrm{m}}(y)/\tau_{\mathrm{m}},\;p_{\mathrm{p}}(y)/\tau_{\mathrm{p}}\right)$",
    r"$e_{\mathrm{seq}}(y)=\tau_{E}+s(y)-s_{0}$",
    r"$e_{\mathrm{dt}}(y)=\tau_{E}+g(y)-g_{0}$",
    r"$E(y)=\max\left(e_{\mathrm{base}},\;e_{\mathrm{seq}},\;e_{\mathrm{dt}}\right)$",
    r"$p_{\mathrm{deg}}(y)=\min\left(0.1964\,E(y),\;1\right)\quad (y\geq 103)$",
]
for yy, eq in zip(EQ_Y, eqs):
    ax.text(IN_X, yy, eq, fontsize=10.6, color=S.INK, va="center", ha="left", zorder=6)

ax.text(IN_X + 1.44, EQ_Y[1], "3-row run, else 0", fontsize=6.9, color=S.SLATE,
        va="center", ha="left", zorder=6)
ax.text(IN_X + 1.44, EQ_Y[2], "prior base, else 0", fontsize=6.9, color=S.SLATE,
        va="center", ha="left", zorder=6)

ax.plot([IN_X, IN_R], [0.775, 0.775], color="#E8D2AB", lw=0.75, zorder=5)
ax.text(IN_X, 0.695,
        "gates: 3-row run (seq); prior base peak ≥ 0.7895, g ≥ 3.5 (dt)",
        fontsize=6.8, color=S.SLATE, va="center", ha="left", zorder=6)
ax.text(IN_X, 0.575,
        r"$\tau_{\mathrm{m}}=0.9752,\;\tau_{\mathrm{p}}=0.4555,\;\tau_E=1.0154,\;s_0=7.3906,\;g_0=3.5$",
        fontsize=6.9, color=S.SLATE, va="center", ha="left", zorder=6)

# =================================================================== right column
RX, RW = 5.42, 1.90

# C1: calibrated probability (solid amber)
c1_b, c1_t = 1.555, top
box(RX, c1_b, RW, c1_t - c1_b, fc=S.AMBER, ec="none", lw=0.0, r=0.08)
ax.text(RX + 0.15, 2.055, "Calibrated probability", fontsize=8.0, fontweight="bold",
        color="#FFFFFF", va="center", ha="left", zorder=6)
ax.text(RX + 0.15, 1.900, r"$p_{\mathrm{deg}}(y)$", fontsize=15.5, fontweight="bold",
        color="#FFFFFF", va="center", ha="left", zorder=6)
ax.text(RX + 0.15, 1.745, r"alarm at the first $y$ with $p_{\mathrm{deg}}(y)\geq\tau$",
        fontsize=7.2, color="#FFF7E8", va="center", ha="left", zorder=6)
ax.text(RX + 0.15, 1.635, "τ = 0.1994 · 40 pooled clean scans",
        fontsize=7.0, color="#FFF3DF", va="center", ha="left", zorder=6)

# C2: classifier
c2_b, c2_t = 0.990, 1.450
box(RX, c2_b, RW, c2_t - c2_b, fc=S.PANEL, ec=S.RULE, lw=0.8, r=0.06)
ax.add_patch(FancyBboxPatch((RX + 0.045, c2_b + 0.05), 0.05, c2_t - c2_b - 0.10,
                            boxstyle="round,pad=0,rounding_size=0.025", fc="#3A424E",
                            ec="none", zorder=4))
ax.text(RX + 0.19, 1.360, "Damage classifier", fontsize=8.8, fontweight="bold",
        color=S.INK, va="center", ha="left", zorder=5)
ax.text(RX + 0.19, 1.225, "at the alarm line: clean, blunting,", fontsize=7.3,
        color=S.SLATE, va="center", ha="left", zorder=5)
ax.text(RX + 0.19, 1.105, "fracture, double tip, debris", fontsize=7.3,
        color=S.SLATE, va="center", ha="left", zorder=5)

# C3: reconstruction
c3_b, c3_t = CH_Y0, 0.925
box(RX, c3_b, RW, c3_t - c3_b, fc=S.PANEL, ec=S.RULE, lw=0.8, r=0.06)
ax.add_patch(FancyBboxPatch((RX + 0.045, c3_b + 0.05), 0.05, c3_t - c3_b - 0.10,
                            boxstyle="round,pad=0,rounding_size=0.025", fc=S.CYAN_DARK,
                            ec="none", zorder=4))
ax.text(RX + 0.19, 0.815, "Reconstruction", fontsize=8.8, fontweight="bold",
        color=S.INK, va="center", ha="left", zorder=5)
ax.text(RX + 0.19, 0.690, "after the scan: tip radius per line", fontsize=7.3,
        color=S.SLATE, va="center", ha="left", zorder=5)
ax.text(RX + 0.19, 0.570, "+ deconvolved surface height map", fontsize=7.3,
        color=S.SLATE, va="center", ha="left", zorder=5)

# connectors: exceedance -> p_deg -> (classifier, reconstruction)
y_in = (c1_b + c1_t) / 2
arrow(BOX_X + BOX_W, y_in, RX, y_in, color=S.AMBER_DARK, lw=1.6, ms=8.5)
SPX = 5.31
c2_mid = (c2_b + c2_t) / 2
c3_mid = (c3_b + c3_t) / 2
ax.plot([SPX, SPX], [c3_mid, y_in], color=S.SLATE, lw=1.25, zorder=3, solid_capstyle="butt")
arrow(SPX, c2_mid, RX, c2_mid, color=S.SLATE, lw=1.25, ms=8.0)
arrow(SPX, c3_mid, RX, c3_mid, color=S.SLATE, lw=1.25, ms=8.0)

# =================================================================== bottom strip
ax.plot([0.02, FW - 0.02], [0.380, 0.380], color=S.RULE, lw=0.8, zorder=1)
ax.add_patch(Circle((0.075, 0.205), 0.036, fc=S.AMBER, ec="none", zorder=4))
ax.text(0.15, 0.205, "Strictly causal", fontsize=7.9, fontweight="bold", color=S.INK,
        va="center", ha="left", zorder=5)
ax.text(0.98, 0.205, "row y sees only rows 0…y  ·  deterministic replay", fontsize=7.7,
        color=S.SLATE, va="center", ha="left", zorder=5)
ax.text(FW - 0.02, 0.205, "NumPy / SciPy / standard library only  ·  no GPU", fontsize=7.7,
        fontweight="bold", color=S.CYAN_DARK, va="center", ha="right", zorder=5)

S.save(fig, "fig1_method")
print("saved fig1_method.png")

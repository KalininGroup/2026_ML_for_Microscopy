"""Report Fig. 3 (spatial profile along x and y, in-hole drop timing) and Fig. S1 (checks).

    python profile_figures.py      # after profiles_2d.py; a few seconds
Writes outputs/rep_fig3_profiles.png and outputs/rep_figS1_checks.png.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heatmodel as hm  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlesize": 8, "axes.titlelocation": "left", "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7})
C10, C03, CEARLY = "#1b6ca8", "#d9822b", "#6B6B6B"


def letter(ax, s, dx=-0.2):
    ax.text(dx, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=9)


def holes(ax, centres=(-4.5, 0, 4.5)):
    for xc in centres:
        ax.axvspan(xc - 1.25, xc + 1.25, color="#9ecae1", alpha=0.35, lw=0)


def fig_profiles(path):
    L = pd.read_csv(OUT / "prof2d_lines.csv"); S = pd.read_csv(OUT / "prof2d_timeseries.csv")
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.45), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.0, 1.05]))
    # a: 2-D map at the end of 300 us
    ax = axs[0]
    import hybrid_offset as ho
    keep, _, _ = pickle.load(open(ROOT / ".rep_fields.pkl", "rb")); basis, _ = ho.mesh()
    m = basis.mesh; T = keep[300e-6] + hm.T0
    sel = np.all(np.abs(m.p[:, m.t]) < 9.5e-6, axis=(0, 1))
    tp = ax.tripcolor(m.p[0] * 1e6, m.p[1] * 1e6, m.t[:, sel].T, T, shading="gouraud", cmap="inferno", vmin=300)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            ax.add_patch(Circle((i * 4.5, j * 4.5), 1.25, fill=False, ec="w", lw=0.5, ls=":"))
    ax.plot([-9, 9], [0, 0], color="w", lw=0.5, alpha=0.6); ax.plot([0, 0], [-9, 9], color="w", lw=0.5, alpha=0.6)
    ax.set_xlim(-9, 9); ax.set_ylim(-9, 9); ax.set_aspect("equal"); ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_title("End of 300 µs pulse")
    cb = fig.colorbar(tp, ax=ax, fraction=0.046, pad=0.03); cb.set_label("T (K)", fontsize=7, labelpad=1); cb.ax.tick_params(labelsize=7)
    # b, c: line profiles
    for ax, axis, ttl in ((axs[1], "x", "Along x (y = 0)"), (axs[2], "y", "Along y (x = 0)")):
        holes(ax)
        for ts, lab, c, lw in ((10e-3, "end of 10 ms", C10, 1.3), (300e-6, "end of 300 µs", C03, 1.3), (1e-6, "after 1 µs", CEARLY, 0.9)):
            g = L[(L.axis == axis) & np.isclose(L.t_s, ts)]
            ax.plot(g.pos_um, g.T_K, color=c, lw=lw, label=lab)
        ax.set_xlim(-9, 9); ax.set_ylim(290, 620); ax.set_xlabel(f"{axis} (µm)"); ax.set_title(ttl)
    axs[1].set_ylabel("T (K)"); axs[2].set_yticklabels([])
    for ts, lab, c, y in ((10e-3, "10 ms", C10, 536), (300e-6, "300 µs", C03, 436), (1e-6, "1 µs", CEARLY, 322)):
        axs[1].text(8.8, y, lab, color=c, fontsize=7, ha="right", va="bottom", fontweight="bold")
    # d: timing
    ax = axs[3]
    t = S.t_s.values; m_ = t > 0
    ax.plot(t[m_] * 1e3, (S.centre - S.edge_x)[m_], color="k", lw=1.2, label="centre − edge")
    ax.plot(t[m_] * 1e3, S.hole_avg[m_], color=C10, lw=1.2, ls="--", label="hole average")
    for tk in (300e-6, 10e-3):
        ax.axvline(tk * 1e3, ymax=0.78, color=C03 if tk < 1e-3 else C10, lw=0.7, ls=":")
    ax.set_xscale("log"); ax.set_xlim(1e-7, 40); ax.set_ylim(0, 345); ax.set_xticks([1e-6, 1e-3, 1])
    ax.set_xlabel("time after laser on (ms)"); ax.set_ylabel("temperature rise (K)"); ax.set_title("Shape in ns, level in ms")
    d = (S.centre - S.edge_x).values; t90 = t[np.argmax(d >= 0.9 * d[-1])]
    ax.annotate(f"{t90*1e9:.0f} ns", xy=(t90 * 1e3, 0.9 * d[-1]), xytext=(t90 * 1e3 * 0.05, 0.9 * d[-1] + 45), fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.6, borderaxespad=0.0)
    for a_, l in zip(axs, "abcd"):
        letter(a_, l, -0.28 if l in "ad" else -0.12)
    fig.tight_layout(w_pad=0.5); fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    return fig


def fig_checks(path):
    ck = pd.read_csv(OUT / "prof2d_checks.csv").iloc[0]
    draws = pd.read_csv(OUT / "hybrid_draws.csv")
    cw = draws[(draws.version == "base") & (draws.case.str.startswith("CW")) & (draws.draw > 0)].unscaled_K_per_mW.values
    s10 = pd.read_csv(ROOT / "data" / "figure-s10-cw-mose2-eels.csv")
    P = s10.reported_laser_power_mW.values; E = s10.approx_exciton_A_peak_eV.values * 1e3
    sl, ic = np.polyfit(P, E, 1)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2), gridspec_kw=dict(width_ratios=[1.0, 0.7, 1.0]))
    ax = axs[0]; ax.plot(P, E, "o", ms=3.5, color="k"); xx = np.linspace(0, P.max() * 1.05, 10); ax.plot(xx, sl * xx + ic, color="#d62728", lw=1)
    ax.set_xlabel("CW power (mW)"); ax.set_ylabel("A-exciton peak (meV)"); ax.set_title("Paper's EELS (SI Fig. S10)")
    ax.text(0.95, 0.92, f"{sl:.1f} meV/mW\n→ 17 K/mW", transform=ax.transAxes, ha="right", va="top", fontsize=7)
    ax = axs[1]
    ax.bar([0, 1], [np.median(cw), 17.0], color=["#bdbdbd", C10], width=0.6)
    ax.errorbar([0], [np.median(cw)], yerr=[[np.median(cw) - np.percentile(cw, 5)], [np.percentile(cw, 95) - np.median(cw)]], color="k", lw=0.8, capsize=2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["before\n(η = 1)", "after\n(η = 0.13)"], fontsize=7); ax.set_ylabel("CW rise (K/mW)")
    ax.set_title("Calibration, bare MoSe₂"); ax.text(1, 17 + 6, "17.0", ha="center", fontsize=7)
    ax = axs[2]
    x = np.arange(2); w = 0.36
    rad = [ck.hole_avg_300us_axisym_K, ck.hole_avg_10ms_axisym_K]; two = [ck.hole_avg_300us_2d_K, ck.hole_avg_10ms_2d_K]
    ax.bar(x - w / 2, rad, w, color="#9ecae1", label="radial solver × 2-D factor")
    ax.bar(x + w / 2, two, w, color=C10, label="full 2-D finite elements")
    for xi, a, b in zip(x, rad, two):
        ax.text(xi - w / 2, a + 6, f"{a:.0f}", ha="center", fontsize=7); ax.text(xi + w / 2, b + 6, f"{b:.0f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(["MoSe₂ 300 µs", "MoSe₂ 10 ms"]); ax.set_ylim(298, 720); ax.set_ylabel("hole average, 9.2 mW (K)")
    ax.set_title("Two solvers agree"); ax.legend(loc="upper left", fontsize=6.5)
    for a_, l in zip(axs, "abc"):
        letter(a_, l, -0.3)
    fig.tight_layout(w_pad=0.8); fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    return fig


if __name__ == "__main__":
    fig_profiles(OUT / "rep_fig3_profiles.png"); fig_checks(OUT / "rep_figS1_checks.png")

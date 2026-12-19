"""Figures for the hand-off (called from pulse_heating.run_all)."""
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import pulse_heating as ph

COL = {"graphene": "#1b7a4b", "MoSe2": "#c0392b"}


def make_all(res, m):
    ph.OUT.mkdir(exist_ok=True)
    fig_heating(res, m)
    fig_tornado(res)
    fig_cw(res, m)
    fig_radial(res)


def fig_heating(res, m):
    models = ph.sample_models(1500, seed=3)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    for j, (name, sub, P, tp) in enumerate(ph.CASES):
        for row, kind in enumerate(("lin", "log")):
            ax = axes[row, j]
            t = np.linspace(0, 1.5 * tp, 600) if kind == "lin" else np.logspace(-9, np.log10(3 * tp), 600)
            T = np.array([ph.lumped(mm, sub, P, tp, t) for mm in models])
            lo, hi = np.percentile(T, [5, 95], axis=0)
            ax.fill_between(t * 1e3, lo, hi, color=COL[sub], alpha=0.22, lw=0, label="5–95 % range")
            ax.plot(t * 1e3, ph.lumped(m, sub, P, tp, t), color=COL[sub], lw=2, label="nominal")
            ax.axvline(tp * 1e3, color="k", ls=":", lw=1)
            ax.axhline(ph.T0, color="grey", lw=0.8)
            if kind == "log":
                ax.set_xscale("log"); ax.set_xlabel("elapsed time since laser on (ms, log)")
            else:
                ax.set_xlabel("elapsed time since laser on (ms)")
            if j == 0:
                ax.set_ylabel("temperature (K)")
            if row == 0:
                ax.set_title(name, fontsize=10)
            ax.set_ylim(280, max(hi.max() * 1.05, 340))
            if row == 0 and j == 0:
                ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.suptitle("Modeled heating and cooling at 9.2 mW (dotted line: pulse end; log row shows the ns rise)", fontsize=11)
    fig.tight_layout()
    fig.savefig(ph.OUT / "fig1_heating_cooling.png", dpi=170)
    plt.close(fig)


def fig_tornado(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, case in zip(axes, (res["cases"][1], res["cases"][0])):
        ref = case["T_end_K"]
        rows = sorted(case["tornado"], key=lambda r: -abs(r["T_at_high"] - r["T_at_low"]))
        for i, r in enumerate(rows):
            lo, hi = sorted((r["T_at_low"], r["T_at_high"]))
            ax.barh(i, hi - lo, left=lo, color=COL[case["substrate"]], alpha=0.75)
            ax.text(hi + 3, i, f"{r['param']} {r['low']:.3g}–{r['high']:.3g}", va="center", fontsize=8)
        ax.axvline(ref, color="k", lw=1)
        ax.set_yticks([]); ax.invert_yaxis()
        ax.set_xlabel("end-of-pulse temperature (K)")
        ax.set_title(case["name"][:2] + " " + case["substrate"] + ": one-at-a-time sensitivity", fontsize=10)
        ax.set_xlim(ax.get_xlim()[0] - 8, ax.get_xlim()[1] + 90)
    fig.tight_layout()
    fig.savefig(ph.OUT / "fig2_sensitivity.png", dpi=170)
    plt.close(fig)


def fig_cw(res, m):
    cw = res["checks"]["cw"]
    rows = ph.read_rows("figure-s10-cw-mose2-eels.csv")
    P = np.array([float(r["reported_laser_power_mW"]) for r in rows])
    E = np.array([float(r["approx_exciton_A_peak_eV"]) for r in rows]) * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(P, E, "o", color="#c0392b")
    ax[0].plot(P, np.polyval(np.polyfit(P, E, 1), P), "-", color="#c0392b")
    ax[0].set_xlabel("CW laser power (mW)"); ax[0].set_ylabel("exciton A peak (meV)")
    ax[0].set_title(f"Fig. S10 (digitized): {cw['S10_slope_meV_per_mW']:.1f} meV/mW, R² = {cw['S10_linear_R2']:.3f}", fontsize=10)
    p = np.linspace(0, 27.5, 50)
    ax[1].plot(p, 77 + m.slope_K_per_mW * p, color="k", lw=2, label=f"fitted model: {cw['fitted_K_per_mW']:.1f} K/mW")
    ap = cw["apriori_literature_k"]
    for k, ls in ((11.0, ":"), (20.0, "--"), (40.0, "-.")):
        ax[1].plot(p, 77 + ap[k]["mean_K_per_mW"] * p, color="#1b7a4b", ls=ls, lw=1.3,
                   label=f"a priori, k = {k:.0f} W/mK (area-mean): {ap[k]['mean_K_per_mW']:.0f} K/mW")
    ax[1].set_xlabel("CW laser power (mW)"); ax[1].set_ylabel("temperature (K), 77 K mount")
    ax[1].legend(frameon=False, fontsize=7.5); ax[1].set_title("Bare suspended MoSe2: model vs published ~17 K/mW", fontsize=10)
    fig.tight_layout()
    fig.savefig(ph.OUT / "fig3_cw_check.png", dpi=170)
    plt.close(fig)


def fig_radial(res):
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for key, ls, lab in (("center", "-", "centre-calibrated"), ("mean", "--", "area-mean-calibrated")):
        d = res["radial"][key]
        ax.plot(d["r_um"], np.array(d["dT_K"]) + ph.T0, ls, color=COL["MoSe2"], label=f"MoSe2, {lab}")
    d = res["radial"]["graphene_center_calib"]
    ax.plot(d["r_um"], np.array(d["dT_K"]) + ph.T0, "-", color=COL["graphene"], label="graphene (G ratio 30)")
    ax.axhline(ph.T0, color="grey", lw=0.8)
    ax.set_xlabel("radius in the 2.5 µm hole (µm)"); ax.set_ylabel("temperature at 300 µs (K)")
    ax.legend(frameon=False, fontsize=8); ax.set_title("Radial profile at the end of a 300 µs, 9.2 mW pulse", fontsize=10)
    fig.tight_layout()
    fig.savefig(ph.OUT / "fig4_radial_profile.png", dpi=170)
    plt.close(fig)

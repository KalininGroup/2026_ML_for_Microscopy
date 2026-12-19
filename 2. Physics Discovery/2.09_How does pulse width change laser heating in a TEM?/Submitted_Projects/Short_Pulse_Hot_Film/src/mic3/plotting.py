"""Publication-grade figures (Hero composite, checks, paired MC, spatial split, TEM, design map)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from mic3.movies import MovieAnalysisResult, compute_roi_fft
from mic3.thermal import EELSCalibrationResult, SimulationResult

PALETTE = {
    "s1": "#0b6e68",      # deep teal (Graphene 10 ms)
    "s2_10": "#b83a2d",   # crimson (MoSe2 10 ms)
    "s2_300": "#d97706",  # amber (MoSe2 300 us)
    "zero": "#475569",    # slate
    "accent": "#1d4ed8",  # cobalt
    "contact": "#7c3aed", # violet (interface contact jump)
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def plot_hero_summary(
    res_s1: SimulationResult,
    res_s2_10: SimulationResult,
    res_s2_300: SimulationResult,
    ensemble: dict[str, object],
    op_map: dict[str, object],
    movie_res: MovieAnalysisResult,
    out_path: Path | str,
) -> Path:
    """Figure 0: 6-panel executive summary figure telling the complete scientific discovery."""
    _apply_style()
    fig = plt.figure(figsize=(15.0, 9.0))
    gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.32)

    # Panel A: Schematic of geometry and two competing thermal timescales
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(-1.0, 1.0)
    ax_a.set_ylim(-0.85, 0.95)
    ax_a.axis("off")
    ax_a.set_title("A. Geometry & Competing Timescales")
    # SiNx support slab (left & right of suspended hole)
    ax_a.add_patch(patches.Rectangle((-0.95, -0.35), 0.55, 0.28, fc="#cbd5e1", ec="#334155", lw=1.2))
    ax_a.add_patch(patches.Rectangle((0.40, -0.35), 0.55, 0.28, fc="#cbd5e1", ec="#334155", lw=1.2))
    # Suspended 2D film + a-WSe_x spanning across hole & rim
    ax_a.add_patch(patches.Rectangle((-0.95, -0.07), 1.90, 0.08, fc=PALETTE["s2_300"], ec="#92400e", lw=1.0))
    # Gaussian laser beam envelope from above
    bx = np.linspace(-0.85, 0.85, 120)
    by = 0.05 + 0.58 * np.exp(-2.0 * (bx / 0.65) ** 2)
    ax_a.fill_between(bx, 0.05, by, color="#ef4444", alpha=0.18)
    ax_a.plot(bx, by, color="#dc2626", lw=1.8)
    ax_a.text(0.0, 0.72, "785 nm Gaussian beam\n(5.2 × 3.7 μm, 40° tilt)", ha="center", va="center",
              fontsize=8.3, color="#991b1b", fontweight="bold")
    # Annotations for hole, rim, timescales
    ax_a.annotate("", xy=(-0.40, -0.45), xytext=(0.40, -0.45),
                  arrowprops={"arrowstyle": "<->", "color": "#0f172a", "lw": 1.2})
    ax_a.text(0.0, -0.53, "2.5 μm suspended hole", ha="center", va="top", fontsize=8.0, fontweight="bold")
    ax_a.text(0.0, -0.68, "Fast film: τ_hole ~ 0.03 μs\n(equilibrates in <1 μs)",
              ha="center", va="top", fontsize=7.9, color=PALETTE["s2_10"],
              bbox={"boxstyle": "round,pad=0.25", "fc": "#fef2f2", "ec": "#fca5a5"})
    ax_a.text(-0.68, -0.21, "200 nm SiN$_x$\n(slow: ms)", ha="center", va="center", fontsize=7.5, color="#1e293b")
    ax_a.text(0.68, -0.21, "200 nm SiN$_x$\n(to 250 μm)", ha="center", va="center", fontsize=7.5, color="#1e293b")
    ax_a.annotate("Rim contact\nR_contact", xy=(0.40, -0.05), xytext=(0.56, 0.25),
                  fontsize=7.6, color=PALETTE["contact"], fontweight="bold",
                  arrowprops={"arrowstyle": "->", "color": PALETTE["contact"], "lw": 1.2})

    # Panel B: Heating & cooling curves (log time)
    ax_b = fig.add_subplot(gs[0, 1])
    for res, col, lbl in [
        (res_s2_10, PALETTE["s2_10"], "S2 MoSe$_2$ · 10 ms"),
        (res_s2_300, PALETTE["s2_300"], "S2 MoSe$_2$ · 300 μs"),
        (res_s1, PALETTE["s1"], "S1 Graphene · 10 ms"),
    ]:
        t_us = res.times_s * 1e6
        m = t_us >= 0.05
        ax_b.semilogx(t_us[m], res.t_center_k[m], color=col, lw=2.2, label=lbl)
    m300 = (res_s2_300.times_s * 1e6) >= 0.05
    ax_b.semilogx(res_s2_300.times_s[m300] * 1e6, res_s2_300.t_support_rim_k[m300],
                  ":", color=PALETTE["s2_300"], lw=1.6, label="S2 300 μs SiN$_x$ rim")
    ax_b.axvline(300.0, color=PALETTE["s2_300"], ls="--", lw=1.0, alpha=0.7)
    ax_b.axvline(10000.0, color=PALETTE["s2_10"], ls="--", lw=1.0, alpha=0.7)
    ax_b.set_xlabel("Elapsed time from turn-on (μs, log)")
    ax_b.set_ylabel("Temperature (K)")
    ax_b.set_title("B. Multi-Scale Pulsed Heating & Cooling")
    ax_b.set_xlim(0.05, 35000)
    ax_b.set_ylim(288, 570)
    ax_b.grid(True, which="both", alpha=0.20)
    ax_b.legend(loc="upper left", fontsize=7.8)

    # Panel C: Paired Monte Carlo headline result (10 ms -> 300 us on identical draws)
    ax_c = fig.add_subplot(gs[0, 2])
    paired = ensemble["paired"]
    items = [
        ("Center ΔT\nreduction", paired["center_reduction_10ms_minus_300us_k"], PALETTE["s2_10"]),
        ("Support rim\nreduction", paired["support_reduction_10ms_minus_300us_k"], PALETTE["s2_300"]),
        ("Film-side grad\nreduction", paired["film_gradient_reduction_10ms_minus_300us_k"], PALETTE["accent"]),
    ]
    y_idx = np.arange(len(items))
    for i, (lbl, st, col) in enumerate(items):
        ax_c.plot([st["min"], st["max"]], [i, i], color=col, lw=1.5, alpha=0.45)
        ax_c.plot([st["p10"], st["p90"]], [i, i], color=col, lw=8.0, solid_capstyle="round", alpha=0.88)
        ax_c.scatter([st["p50"]], [i], s=55, fc="white", ec="#0f172a", lw=1.6, zorder=5)
        ax_c.text(max(st["p50"], 12.0), i + 0.26, f"{st['p50']:.1f} K [{st['p10']:.1f}–{st['p90']:.1f}]",
                  ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ret = paired["retained_temp_rise_fraction"]
    ax_c.set_yticks(y_idx)
    ax_c.set_yticklabels([x[0] for x in items], fontsize=8.5)
    ax_c.set_xlabel("Paired reduction: 10 ms minus 300 μs (K)")
    ax_c.set_title("C. Paired Pulse-Width Effect (N=80)")
    ax_c.set_xlim(-4, 94)
    ax_c.set_ylim(-1.05, 2.75)
    ax_c.grid(True, axis="x", alpha=0.25)
    ax_c.text(
        0.50, 0.04,
        f"Retained rise: {ret['p50']*100:.1f}% [{ret['p10']*100:.1f}–{ret['p90']*100:.1f}%]  |  Cooler: {paired['frac_draws_300us_cooler_than_10ms']*100:.0f}%",
        transform=ax_c.transAxes, ha="center", va="bottom", fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#ecfdf5", "ec": "#6ee7b7"},
    )

    # Panel D: Corrected spatial profile separating Delta T_film vs Delta T_contact
    ax_d = fig.add_subplot(gs[1, 0])
    r_um = res_s2_300.r_m * 1e6
    ax_d.semilogx(r_um, res_s2_10.t_profile_end_k, color=PALETTE["s2_10"], lw=2.2,
                  label=f"S2 10 ms (film {res_s2_10.delta_t_film_k:.0f} K + contact {res_s2_10.delta_t_contact_k:.0f} K)")
    ax_d.semilogx(r_um, res_s2_300.t_profile_end_k, color=PALETTE["s2_300"], lw=2.2,
                  label=f"S2 300 μs (film {res_s2_300.delta_t_film_k:.0f} K + contact {res_s2_300.delta_t_contact_k:.0f} K)")
    ax_d.semilogx(r_um, res_s1.t_profile_end_k, color=PALETTE["s1"], lw=1.9,
                  label=f"S1 10 ms (film {res_s1.delta_t_film_k:.0f} K)")
    ax_d.axvspan(r_um.min(), 1.25, color="#f1f5f9", alpha=0.9, zorder=0)
    ax_d.axvline(1.25, color="#334155", ls="--", lw=1.1)
    # Mark T(R-) and T(R+) on S2 300 us
    ax_d.scatter([1.25], [res_s2_300.t_end_film_edge_k], color=PALETTE["accent"], s=32, zorder=6)
    ax_d.scatter([1.25], [res_s2_300.t_end_support_rim_k], color=PALETTE["contact"], s=32, zorder=6)
    ax_d.annotate("Film edge T(R$^-$)\nvs. rim T(R$^+$)", xy=(1.25, res_s2_300.t_end_film_edge_k),
                  xytext=(5.5, 440), fontsize=7.8,
                  arrowprops={"arrowstyle": "->", "color": PALETTE["contact"], "lw": 1.2},
                  bbox={"boxstyle": "round,pad=0.25", "fc": "#f5f3ff", "ec": "#c4b5fd"})
    ax_d.set_xlabel("Radius r from hole center (μm, log)")
    ax_d.set_ylabel("End-of-pulse T(r) (K)")
    ax_d.set_title("D. Film-Side vs. Rim-Contact Drop")
    ax_d.set_xlim(0.05, 260)
    ax_d.set_ylim(290, 575)
    ax_d.grid(True, which="both", alpha=0.20)
    ax_d.legend(loc="lower left", fontsize=7.4)

    # Panel E: Registered TEM Controls (S1 layered order vs S2 pre-existing lattice)
    ax_e = fig.add_subplot(gs[1, 1])
    if movie_res.movies_available and movie_res.s1_controls and movie_res.s2_controls:
        labels = ["0 mW\n(f0)", "8.9 mW\n(f75)", "9.2\nf76", "9.2\nf77", "9.2\nf78", "9.2\nf79", "9.2\nf80"]
        x = np.arange(len(labels))
        s1_base = movie_res.s1_controls[0].fft_snr
        s2_base = movie_res.s2_controls[0].fft_snr
        s1_y = [c.fft_snr / s1_base for c in movie_res.s1_controls]
        s2_y = [c.fft_snr / s2_base for c in movie_res.s2_controls]
        s1_err = [
            [(c.fft_snr - c.roi_shift_snr_min) / s1_base for c in movie_res.s1_controls],
            [(c.roi_shift_snr_max - c.fft_snr) / s1_base for c in movie_res.s1_controls],
        ]
        s2_err = [
            [(c.fft_snr - c.roi_shift_snr_min) / s2_base for c in movie_res.s2_controls],
            [(c.roi_shift_snr_max - c.fft_snr) / s2_base for c in movie_res.s2_controls],
        ]
        ax_e.errorbar(x - 0.12, s1_y, yerr=s1_err, fmt="-o", color=PALETTE["s1"], lw=1.8, ms=4.8,
                      capsize=3, label=f"S1 Graphene (002) (f80={movie_res.s1_frame80_over_frame0_ratio:.2f}×)")
        ax_e.errorbar(x + 0.12, s2_y, yerr=s2_err, fmt="-s", color=PALETTE["s2_10"], lw=1.8, ms=4.8,
                      capsize=3, label=f"S2 MoSe$_2$ lattice (f80={movie_res.s2_frame80_over_frame0_ratio:.2f}×)")
        ax_e.axhline(1.0, color="#64748b", ls=":", lw=1.1)
        ax_e.set_xticks(x)
        ax_e.set_xticklabels(labels, fontsize=7.8)
        ax_e.set_ylabel("Registered FFT SNR / 0 mW control")
        ax_e.set_ylim(0.4, 8.2)
        ax_e.legend(loc="upper left", fontsize=7.4)
        ax_e.text(0.03, 0.72, "Error bars: ±15 px ROI shift\nS2 f0 already has MoSe$_2$ lattice",
                  transform=ax_e.transAxes, ha="left", va="top", fontsize=7.1,
                  bbox={"boxstyle": "round,pad=0.22", "fc": "#f8fafc", "ec": "#cbd5e1"})
    else:
        ax_e.text(0.5, 0.5, "TEM movies not downloaded", ha="center", va="center")
    ax_e.set_title("E. Registered TEM Controls (f0, f75, f76–80)")
    ax_e.grid(True, axis="y", alpha=0.25)

    # Panel F: Waviks Operating Design Map (MoSe2)
    ax_f = fig.add_subplot(gs[1, 2])
    pw = np.array(op_map["pulse_widths_us"])
    pw_ms = pw * 1e-3
    p_arr = np.array(op_map["powers_mw"])
    t_grid = np.array(op_map["t_center_k"])
    cf = ax_f.contourf(pw_ms, p_arr, t_grid.T, levels=np.linspace(300, 750, 19), cmap="magma", extend="max")
    cs = ax_f.contour(pw_ms, p_arr, t_grid.T, levels=[400, 460, 533, 600], colors="white", linewidths=0.9, alpha=0.8)
    ax_f.clabel(cs, fmt="%.0f K", fontsize=7.3, inline=True)
    # Plot iso-temperature recovery curve matching 9.2 mW 10 ms
    p_iso = np.array(op_map["p_iso_nominal_mw"])
    ax_f.plot(pw_ms, p_iso, "--", color="#38bdf8", lw=2.0, label="Iso-T curve (533 K)")
    ax_f.scatter([10.0, 0.3], [9.2, 9.2], s=60, fc=["#ef4444", "#fbbf24"], ec="white", lw=1.4, zorder=6)
    ax_f.annotate("10 ms", xy=(10.0, 9.2), xytext=(14.0, 6.2), color="white", fontsize=8.0, fontweight="bold",
                  arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.0})
    ax_f.annotate("300 μs", xy=(0.3, 9.2), xytext=(0.03, 12.8), color="#fde68a", fontsize=8.0, fontweight="bold",
                  arrowprops={"arrowstyle": "->", "color": "#fde68a", "lw": 1.0})
    ax_f.set_xscale("log")
    ax_f.set_xlim(0.01, 100.0)
    ax_f.set_ylim(1.0, 20.0)
    ax_f.set_xlabel("Pulse width (ms, log)")
    ax_f.set_ylabel("Reported laser power (mW)")
    ax_f.set_title("F. MoSe$_2$ Operating Design Map")
    ax_f.legend(loc="lower left", fontsize=7.5)
    cbar = fig.colorbar(cf, ax=ax_f, pad=0.02, aspect=22)
    cbar.set_label("Peak center T (K)", fontsize=8.2)

    fig.suptitle(
        "Challenge 2.9: 33× Shorter Laser Pulses Retain ~74% of Peak Temperature Rise While Cooling the SiN$_x$ Support",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_checks_and_calibration(
    calib: EELSCalibrationResult,
    zero_res: SimulationResult,
    out_path: Path | str,
) -> Path:
    """Figure 1: Check 2 (CW EELS fit + LOO-CV + residuals) & Check 1 (0 mW conservation)."""
    _apply_style()
    fig = plt.figure(figsize=(12.6, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.3, 1.0], hspace=0.14, wspace=0.28)

    p = np.array(calib.powers_mw)
    t_obs = np.array(calib.inferred_temp_k)
    t_mod = np.array(calib.modeled_temp_k)
    t_loo = np.array(calib.loo_cv_pred_k)
    res_k = np.array(calib.residuals_k)
    p_line = np.linspace(0.0, max(p) * 1.05, 100)

    # Panel A (top-left): CW EELS calibration & LOO-CV
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(p_line, 77.0 + 17.0 * p_line, "--", color="#64748b", lw=1.4, label="Published estimate (~17 K/mW)")
    ax.plot(p, t_mod, "-o", color=PALETTE["s2_10"], lw=2.1, ms=5.0,
            label=f"Calibrated 2D PDE ({calib.model_slope_k_per_mw:.2f} K/mW, RMSE={calib.rmse_k:.1f} K)")
    ax.scatter(p[1:], t_loo[1:], marker="x", s=45, color=PALETTE["accent"], lw=1.6, zorder=6,
               label=f"LOO-CV predictions (RMSE={calib.loo_cv_rmse_k:.1f} K)")
    ax.scatter(p, t_obs, s=60, fc="white", ec="#0f172a", lw=1.7, zorder=5,
               label=f"Fig. S10 EELS inversion ({calib.eels_slope_origin_k_per_mw:.2f} K/mW)")
    ax.set_ylabel("Bare MoSe$_2$ T (K)")
    ax.set_title("Check 2: CW EELS Calibration & LOO Cross-Validation (77 K mount)")
    ax.set_xlim(-0.8, 29.5)
    ax.set_ylim(50, 610)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8)
    ax.tick_params(labelbottom=False)
    ax.text(
        0.97, 0.07,
        f"Effective CW calibration factor $c_{{\\mathrm{{cal}}}}={calib.fitted_calibration_factor:.3f}$\n"
        f"(Fitted to these 7 CW points; not independent validation)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f8fafc", "ec": "#cbd5e1"},
    )

    # Panel A-bottom: residuals for all 7 EELS points
    ax_r = fig.add_subplot(gs[1, 0], sharex=ax)
    ax_r.axhline(0.0, color="#0f172a", lw=1.0)
    ax_r.bar(p, res_k, width=1.1, color=PALETTE["s2_10"], alpha=0.75, edgecolor="#7f1d1d")
    ax_r.set_xlabel("Reported CW laser power (mW)")
    ax_r.set_ylabel("Residual (K)")
    ax_r.set_ylim(-55, 58)
    ax_r.grid(True, alpha=0.25)

    # Panel B (right, spanning both rows): Check 1 — Zero-power conservation
    ax_z = fig.add_subplot(gs[:, 1])
    t_ms = zero_res.times_s * 1e3
    ax_z.plot(t_ms, zero_res.t_center_k, color=PALETTE["zero"], lw=2.4, label="Production 2D PDE center (0 mW)")
    ax_z.plot(t_ms, zero_res.t_0d_k, ":", color=PALETTE["accent"], lw=2.2, label="0D RC model (0 mW)")
    ax_z.axvspan(0.0, zero_res.pulse_width_us * 1e-3, color="#e2e8f0", alpha=0.45, label="Nominal 10 ms gate")
    ax_z.set_xlabel("Elapsed time from gate open (ms)")
    ax_z.set_ylabel("Film temperature (K)")
    ax_z.set_title("Check 1: Zero-Power Conservation (Full Matrix Solve)")
    ax_z.set_ylim(295.0, 301.0)
    ax_z.grid(True, alpha=0.25)
    ax_z.legend(loc="upper right", fontsize=8.6)
    max_drift = float(np.max(np.abs(zero_res.t_center_k - zero_res.t0_k)))
    ax_z.text(
        0.5, 0.22,
        f"Max drift from $T_0 = 298.00$ K: {max_drift:.2e} K\n"
        f"(Full tridiagonal PDE executed at every timestep)",
        transform=ax_z.transAxes, ha="center", va="center", fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.4", "fc": "#ecfdf5", "ec": "#6ee7b7"},
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_pulsed_cases(
    res_s1: SimulationResult,
    res_s2_10: SimulationResult,
    res_s2_300: SimulationResult,
    ensemble: dict[str, object],
    out_path: Path | str,
) -> Path:
    """Figure 2: Heating/cooling curves + marginal intervals + paired pulse-width differences."""
    _apply_style()
    fig = plt.figure(figsize=(14.4, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.15], wspace=0.42)

    # Panel A: Linear time heating & cooling
    ax1 = fig.add_subplot(gs[0, 0])
    for res, col, lbl in [
        (res_s2_10, PALETTE["s2_10"], "S2 MoSe$_2$ · 10 ms (2D PDE)"),
        (res_s2_300, PALETTE["s2_300"], "S2 MoSe$_2$ · 300 μs (2D PDE)"),
        (res_s1, PALETTE["s1"], "S1 Graphene · 10 ms (2D PDE)"),
    ]:
        t_ms = res.times_s * 1e3
        mask = t_ms <= 26.0
        ax1.plot(t_ms[mask], res.t_center_k[mask], color=col, lw=2.3, label=lbl)
        ax1.plot(t_ms[mask], res.t_0d_k[mask], "--", color=col, lw=1.1, alpha=0.6)
    ax1.axvline(10.0, color="#94a3b8", ls=":", lw=1.1)
    ax1.axvline(0.3, color=PALETTE["s2_300"], ls=":", lw=1.1)
    ax1.set_xlabel("Elapsed time from laser turn-on (ms)")
    ax1.set_ylabel("Hole-center temperature (K)")
    ax1.set_title("A. Heating & Cooling (Linear Time)")
    ax1.set_xlim(-0.3, 25.0)
    ax1.set_ylim(285, 610)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.8)
    ax1.text(0.03, 0.04, "Dashed = matched 0D RC ($R_{\\mathrm{0D}}=2.5 w_{\\mathrm{eff}}$)",
             transform=ax1.transAxes, fontsize=7.4, color="#475569")

    # Panel B: Marginal 10-90% end-of-pulse center temperatures
    ax2 = fig.add_subplot(gs[0, 1])
    marg = ensemble["marginal"]
    order = [
        ("S1_graphene_9.2mW_10ms", "S1 Graphene\n9.2 mW, 10 ms", PALETTE["s1"]),
        ("S2_mose2_9.2mW_300us", "S2 MoSe$_2$\n9.2 mW, 300 μs", PALETTE["s2_300"]),
        ("S2_mose2_9.2mW_10ms", "S2 MoSe$_2$\n9.2 mW, 10 ms", PALETTE["s2_10"]),
    ]
    for i, (key, label, col) in enumerate(order):
        st = marg[key]["t_end_center_k"]
        ax2.plot([st["min"], st["max"]], [i, i], color=col, lw=1.5, alpha=0.50)
        ax2.plot([st["p10"], st["p90"]], [i, i], color=col, lw=7.5, solid_capstyle="round", alpha=0.88)
        ax2.scatter([st["p50"]], [i], s=55, fc="white", ec="#0f172a", lw=1.6, zorder=5)
        ax2.text(st["p50"], i + 0.25, f"{st['p50']:.0f} K [{st['p10']:.0f}–{st['p90']:.0f}]",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ov_lo = marg["S2_mose2_9.2mW_10ms"]["t_end_center_k"]["p10"]
    ov_hi = marg["S2_mose2_9.2mW_300us"]["t_end_center_k"]["p90"]
    if ov_hi > ov_lo:
        ax2.axvspan(ov_lo, ov_hi, color="#fef3c7", alpha=0.75, zorder=0,
                    label=f"Marginal overlap\n({ov_lo:.0f}–{ov_hi:.0f} K)")
        ax2.legend(loc="lower right", fontsize=7.6)
    ax2.set_yticks(np.arange(len(order)))
    ax2.set_yticklabels([x[1] for x in order], fontsize=8.5)
    ax2.set_xlabel("End-of-pulse center temperature (K)")
    ax2.set_title("B. Marginal Ranges (10–90%)")
    ax2.set_xlim(345, 655)
    ax2.set_ylim(-0.6, 2.75)
    ax2.grid(True, axis="x", alpha=0.25)

    # Panel C: Paired specimen-matched differences (10 ms minus 300 us)
    ax3 = fig.add_subplot(gs[0, 2])
    paired = ensemble["paired"]
    d_c = np.array(paired["raw_center_reduction_k"])
    d_s = np.array(paired["raw_support_reduction_k"])
    d_f = np.array(paired["raw_film_grad_reduction_k"])
    bins = np.linspace(0, 88, 22)
    ax3.hist(d_c, bins=bins, color=PALETTE["s2_10"], alpha=0.65, edgecolor="white",
             label=f"Center: {paired['center_reduction_10ms_minus_300us_k']['p50']:.1f} K")
    ax3.hist(d_s, bins=bins, color=PALETTE["s2_300"], alpha=0.55, edgecolor="white",
             label=f"Support rim: {paired['support_reduction_10ms_minus_300us_k']['p50']:.1f} K")
    ax3.hist(d_f, bins=bins, color=PALETTE["accent"], alpha=0.70, edgecolor="white",
             label=f"Film grad: {paired['film_gradient_reduction_10ms_minus_300us_k']['p50']:.1f} K")
    ax3.axvline(0.0, color="#0f172a", ls="--", lw=1.0)
    ax3.set_xlabel("Paired difference: 10 ms minus 300 μs (K)")
    ax3.set_ylabel("Paired Monte Carlo draws")
    ax3.set_title("C. Paired Pulse-Width Effect (80/80 > 0)")
    ax3.grid(True, alpha=0.22)
    ax3.legend(loc="upper right", fontsize=7.6)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_spatial_stretch_and_sensitivity(
    res_s1: SimulationResult,
    res_s2_10: SimulationResult,
    res_s2_300: SimulationResult,
    ensemble: dict[str, object],
    oat_rows: list[dict[str, object]],
    out_path: Path | str,
) -> Path:
    """Figure 3: Film-side vs. contact drop radial profiles + OAT sensitivity tornado."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # Panel A: Radial profile with explicit T(0), T(R^-), T(R^+) decomposition
    ax = axes[0]
    r_um = res_s2_300.r_m * 1e6
    ax.semilogx(r_um, res_s2_10.t_profile_end_k, color=PALETTE["s2_10"], lw=2.3,
                label=f"S2 10 ms: ΔT_film={res_s2_10.delta_t_film_k:.1f} K, ΔT_contact={res_s2_10.delta_t_contact_k:.1f} K")
    ax.semilogx(r_um, res_s2_300.t_profile_end_k, color=PALETTE["s2_300"], lw=2.3,
                label=f"S2 300 μs: ΔT_film={res_s2_300.delta_t_film_k:.1f} K, ΔT_contact={res_s2_300.delta_t_contact_k:.1f} K")
    ax.semilogx(r_um, res_s1.t_profile_end_k, color=PALETTE["s1"], lw=2.0,
                label=f"S1 10 ms: ΔT_film={res_s1.delta_t_film_k:.1f} K, ΔT_contact={res_s1.delta_t_contact_k:.1f} K")
    ax.axvspan(r_um.min(), 1.25, color="#f1f5f9", alpha=0.9, zorder=0)
    ax.axvline(1.25, color="#334155", ls="--", lw=1.2)
    ax.scatter([1.25], [res_s2_300.t_end_film_edge_k], color=PALETTE["accent"], s=45, zorder=6)
    ax.scatter([1.25], [res_s2_300.t_end_support_rim_k], color=PALETTE["contact"], s=45, zorder=6)
    ax.text(0.36, 560, "Suspended\n2.5 μm hole", ha="center", fontsize=8.2, color="#334155", fontweight="bold")
    ax.text(14.0, 560, "200 nm holey SiN$_x$\n(to 250 μm Si frame)", ha="center", fontsize=8.2, color="#475569")

    st_f = ensemble["marginal"]["S2_mose2_9.2mW_300us"]["delta_t_film_k"]
    st_c = ensemble["marginal"]["S2_mose2_9.2mW_300us"]["delta_t_contact_k"]
    ax.annotate(
        f"S2 300 μs MC median [10–90%]:\n"
        f"Film drop ΔT_film = {st_f['p50']:.0f} K [{st_f['p10']:.0f}–{st_f['p90']:.0f}]\n"
        f"Rim contact ΔT_contact = {st_c['p50']:.0f} K [{st_c['p10']:.0f}–{st_c['p90']:.0f}]",
        xy=(1.25, res_s2_300.t_end_film_edge_k),
        xytext=(3.8, 452),
        fontsize=7.9,
        arrowprops={"arrowstyle": "->", "color": PALETTE["contact"], "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f5f3ff", "ec": "#c4b5fd"},
    )
    ax.set_xlabel("Radial distance r from hole center (μm, log)")
    ax.set_ylabel("End-of-pulse temperature T(r) (K)")
    ax.set_title("A. Stretch Goal: Film-Side vs. Rim-Contact Drop")
    ax.set_xlim(0.05, 260)
    ax.set_ylim(290, 595)
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="lower left", fontsize=7.5)

    # Panel B: OAT sensitivity tornado (including +/-20% calibration-transfer stress test)
    ax = axes[1]
    labels = [r["parameter"] for r in oat_rows][::-1]
    d_lo = [r["delta_t_low_k"] for r in oat_rows][::-1]
    d_hi = [r["delta_t_high_k"] for r in oat_rows][::-1]
    y = np.arange(len(labels))
    base_t = oat_rows[0]["base_t_k"]

    for i, (lbl, lo, hi) in enumerate(zip(labels, d_lo, d_hi)):
        left, right = min(lo, hi), max(lo, hi)
        col = PALETTE["s2_10"] if "Calibration transfer" in lbl else PALETTE["s2_300"]
        ax.barh(i, right - left, left=left, height=0.58, color=col, alpha=0.82, edgecolor="#1e293b", lw=0.6)
        ax.text(right + 1.5, i, f"{abs(hi - lo):.1f} K", va="center", ha="left", fontsize=8.1, fontweight="bold")
    ax.axvline(0.0, color="#0f172a", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.set_xlabel(f"Shift in $T_{{\\mathrm{{end}}}}$ relative to nominal ({base_t:.1f} K) [K]")
    ax.set_title("B. Parameter & Transfer Sensitivity (S2, 9.2 mW, 300 μs)")
    ax.set_xlim(-45, 72)
    ax.grid(True, axis="x", alpha=0.25)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_tem_movie_annotations(
    movie_res: MovieAnalysisResult,
    out_path: Path | str,
) -> Path | None:
    """Figure 4: Annotated 9.2 mW frames S1 & S2 + line profile + registered 5-frame controls."""
    if not movie_res.movies_available or movie_res.s1_frame_92 is None or movie_res.s2_frame_92 is None:
        return None
    _apply_style()
    fig = plt.figure(figsize=(14.0, 8.7))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.08, 1.08, 1.05], hspace=0.32, wspace=0.34)

    # Row 0, Col 0: S1 frame 80
    ax_s1 = fig.add_subplot(gs[0, 0])
    ax_s1.imshow(movie_res.s1_frame_92)
    x0, y0, x1, y1 = movie_res.s1_roi_box
    ax_s1.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, lw=2.0, ec="#f59e0b", fc="none"))
    bx0, by0, bx1, by1 = movie_res.s1_basal_box
    ax_s1.add_patch(patches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, lw=1.6, ls="--", ec="#38bdf8", fc="none"))
    lp = movie_res.s1_line_profile
    if lp is not None:
        ax_s1.plot([lp.line_start_xy[0], lp.line_end_xy[0]],
                   [lp.line_start_xy[1], lp.line_end_xy[1]], color="#ef4444", lw=2.0)
    ax_s1.text(0.5 * (x0 + x1), y1 + 30, "Edge-on layered order (~0.7 nm)", color="#fde68a",
               ha="center", va="top", fontsize=7.8, fontweight="bold",
               bbox={"facecolor": "black", "alpha": 0.72, "pad": 2.2})
    ax_s1.text(bx0 - 14, 0.5 * (by0 + by1), "Local basal\nfringes", color="#bae6fd",
               ha="right", va="center", fontsize=7.8, fontweight="bold",
               bbox={"facecolor": "black", "alpha": 0.72, "pad": 2.2})
    ax_s1.set_title("A. Movie S1 (Graphene) · 9.2 mW (f80)", fontsize=10.2)
    ax_s1.set_xticks([])
    ax_s1.set_yticks([])

    # Row 0, Col 1: S2 frame 80
    ax_s2 = fig.add_subplot(gs[0, 1])
    ax_s2.imshow(movie_res.s2_frame_92)
    lx0, ly0, lx1, ly1 = movie_res.s2_lattice_box
    ax_s2.add_patch(patches.Rectangle((lx0, ly0), lx1 - lx0, ly1 - ly0, lw=2.0, ec="#22c55e", fc="none"))
    sx0, sy0, sx1, sy1 = movie_res.s2_shell_box
    ax_s2.add_patch(patches.Rectangle((sx0, sy0), sx1 - sx0, sy1 - sy0, lw=1.8, ls="--", ec="#f472b6", fc="none"))
    ax_s2.text(0.5 * (lx0 + lx1), ly1 + 26,
               f"Lattice ROI (f80/f0 = {movie_res.s2_frame80_over_frame0_ratio:.2f}×;\nincludes MoSe$_2$ substrate)",
               color="#bbf7d0", ha="center", va="top", fontsize=7.6, fontweight="bold",
               bbox={"facecolor": "black", "alpha": 0.72, "pad": 2.2})
    ax_s2.text(sx0, sy0 - 14, "Layered shell around cluster", color="#fbcfe8",
               ha="left", va="bottom", fontsize=7.6, fontweight="bold",
               bbox={"facecolor": "black", "alpha": 0.72, "pad": 2.2})
    ax_s2.set_title("B. Movie S2 (MoSe$_2$) · 9.2 mW (f80)", fontsize=10.2)
    ax_s2.set_xticks([])
    ax_s2.set_yticks([])

    # Row 0, Col 2: S1 fringe line profile
    ax_lp = fig.add_subplot(gs[0, 2])
    if lp is not None:
        ax_lp.plot(lp.distances_nm, lp.intensity, color=PALETTE["s1"], lw=2.0)
        y_hi, y_lo = float(np.max(lp.intensity)), float(np.min(lp.intensity))
        ax_lp.set_ylim(y_lo - 15, y_hi + 30)
        for pk in lp.peak_positions_nm:
            y_val = float(np.interp(pk, lp.distances_nm, lp.intensity))
            ax_lp.axvline(pk, color="#ef4444", ls=":", lw=1.1, alpha=0.8)
            ax_lp.scatter([pk], [y_val], color="#ef4444", s=35, zorder=5)
        for i, sp in enumerate(lp.spacings_nm):
            mid = 0.5 * (lp.peak_positions_nm[i] + lp.peak_positions_nm[i + 1])
            y_txt = y_hi + (18 if i % 2 == 0 else 4)
            ax_lp.text(mid, y_txt, f"{sp:.2f} nm", ha="center", va="center", fontsize=7.8,
                       color="#991b1b", fontweight="bold",
                       bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1})
        ax_lp.set_title(f"C. S1 Fringe Profile (mean {lp.mean_spacing_nm:.2f} nm)", fontsize=10.2)
    ax_lp.set_xlabel("Position along red line (nm)")
    ax_lp.set_ylabel("Strip-averaged TEM intensity (a.u.)")
    ax_lp.grid(True, alpha=0.25)

    # Row 1, Col 0: S1 Zoom + FFT
    ax_z1 = fig.add_subplot(gs[1, 0])
    s1_gray = movie_res.s1_frame_92.mean(axis=2)
    ax_z1.imshow(s1_gray[y0:y1, x0:x1], cmap="gray")
    if lp is not None:
        ax_z1.plot([lp.line_start_xy[0] - x0, lp.line_end_xy[0] - x0],
                   [lp.line_start_xy[1] - y0, lp.line_end_xy[1] - y0], color="#ef4444", lw=2.0)
    ax_z1.set_title(f"D. S1 Zoom (FFT d={movie_res.s1_fft_d_nm:.2f} nm, Δk={movie_res.s1_fft_dk_inv_nm:.2f} nm$^{{-1}}$)", fontsize=9.8)
    ax_z1.set_xticks([])
    ax_z1.set_yticks([])
    f1, kx1, ky1, _, _, _ = compute_roi_fft(s1_gray, movie_res.s1_roi_box, movie_res.s1_scale_nm_per_px, (1.1, 1.9))
    ins1 = ax_z1.inset_axes([0.66, 0.04, 0.31, 0.38])
    ins1.imshow(np.log1p(f1), cmap="inferno", extent=[kx1[0], kx1[-1], ky1[0], ky1[-1]])
    ins1.set_xlim(-3.0, 3.0)
    ins1.set_ylim(-3.0, 3.0)
    ins1.set_xticks([])
    ins1.set_yticks([])
    ins1.set_title("2D FFT", fontsize=7, color="white", pad=2)

    # Row 1, Col 1: S2 Zoom + FFT
    ax_z2 = fig.add_subplot(gs[1, 1])
    s2_gray = movie_res.s2_frame_92.mean(axis=2)
    ax_z2.imshow(s2_gray[ly0:ly1, lx0:lx1], cmap="gray")
    ax_z2.set_title(f"E. S2 Zoom (FFT d={movie_res.s2_fft_d_nm:.2f} nm, SNR={movie_res.s2_fft_snr:.0f})", fontsize=9.8)
    ax_z2.set_xticks([])
    ax_z2.set_yticks([])
    f2, kx2, ky2, _, _, _ = compute_roi_fft(s2_gray, movie_res.s2_lattice_box, movie_res.s2_scale_nm_per_px, (3.0, 5.0))
    ins2 = ax_z2.inset_axes([0.66, 0.04, 0.31, 0.38])
    ins2.imshow(np.log1p(f2), cmap="inferno", extent=[kx2[0], kx2[-1], ky2[0], ky2[-1]])
    ins2.set_xlim(-6.0, 6.0)
    ins2.set_ylim(-6.0, 6.0)
    ins2.set_xticks([])
    ins2.set_yticks([])
    ins2.set_title("2D FFT", fontsize=7, color="white", pad=2)

    # Row 1, Col 2: Registered 5-frame controls (f0, f75, f76-f80) with +/-15 px ROI-shift sensitivity
    ax_c = fig.add_subplot(gs[1, 2])
    labels = ["0 mW\nf0", "8.9\nf75", "9.2\nf76", "9.2\nf77", "9.2\nf78", "9.2\nf79", "9.2\nf80"]
    x = np.arange(len(labels))
    s1_b = movie_res.s1_controls[0].fft_snr
    s2_b = movie_res.s2_controls[0].fft_snr
    s1_y = [c.fft_snr / s1_b for c in movie_res.s1_controls]
    s2_y = [c.fft_snr / s2_b for c in movie_res.s2_controls]
    s1_err = [
        [(c.fft_snr - c.roi_shift_snr_min) / s1_b for c in movie_res.s1_controls],
        [(c.roi_shift_snr_max - c.fft_snr) / s1_b for c in movie_res.s1_controls],
    ]
    s2_err = [
        [(c.fft_snr - c.roi_shift_snr_min) / s2_b for c in movie_res.s2_controls],
        [(c.roi_shift_snr_max - c.fft_snr) / s2_b for c in movie_res.s2_controls],
    ]
    ax_c.errorbar(x - 0.13, s1_y, yerr=s1_err, fmt="-o", color=PALETTE["s1"], lw=1.9, ms=4.8,
                  capsize=3, label="S1 Graphene (002) ROI")
    ax_c.errorbar(x + 0.13, s2_y, yerr=s2_err, fmt="-s", color=PALETTE["s2_10"], lw=1.9, ms=4.8,
                  capsize=3, label="S2 MoSe$_2$ lattice ROI")
    ax_c.axhline(1.0, color="#64748b", ls=":", lw=1.1)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(labels, fontsize=8.0)
    ax_c.set_ylabel("Registered FFT SNR / 0 mW baseline")
    ax_c.set_title("F. Registered Controls & ±15 px ROI Range", fontsize=10.2)
    ax_c.grid(True, axis="y", alpha=0.25)
    ax_c.legend(loc="upper left", fontsize=7.8)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_operating_design_map(
    op_map: dict[str, object],
    out_path: Path | str,
) -> Path:
    """Figure 5: Waviks pulse-width x power experimental design map for MoSe2."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))

    pw_ms = np.array(op_map["pulse_widths_us"]) * 1e-3
    p_arr = np.array(op_map["powers_mw"])
    t_grid = np.array(op_map["t_center_k"])
    t_supp = np.array(op_map["t_support_rim_k"])
    dt_film = np.array(op_map["delta_t_film_k"])

    # Panel A: 2D Peak center temperature map + iso-temperature power recovery curve
    ax = axes[0]
    cf = ax.contourf(pw_ms, p_arr, t_grid.T, levels=np.linspace(300, 800, 21), cmap="magma", extend="max")
    cs = ax.contour(pw_ms, p_arr, t_grid.T, levels=[380, 460, 533, 620, 700], colors="white", linewidths=0.9, alpha=0.85)
    ax.clabel(cs, fmt="%.0f K", fontsize=7.8, inline=True)

    p_iso = np.array(op_map["p_iso_nominal_mw"])
    p_lo = np.array(op_map["p_iso_k_sinx_10_mw"])
    p_hi = np.array(op_map["p_iso_k_sinx_2p5_mw"])
    valid = np.isfinite(p_iso) & np.isfinite(p_lo) & np.isfinite(p_hi)
    ax.fill_between(pw_ms[valid], np.minimum(p_lo[valid], p_hi[valid]), np.maximum(p_lo[valid], p_hi[valid]),
                    color="#38bdf8", alpha=0.28, label="Iso-T band ($k_{\\mathrm{SiNx}}$ 2.5–10 W/mK)")
    ax.plot(pw_ms[valid], p_iso[valid], "--", color="#38bdf8", lw=2.2,
            label=f"Power to recover {op_map['target_9p2mW_10ms_t_k']:.0f} K")

    ax.scatter([10.0, 0.3], [9.2, 9.2], s=75, fc=["#ef4444", "#fbbf24"], ec="white", lw=1.6, zorder=6)
    ax.annotate("S2 · 10 ms\n(9.2 mW)", xy=(10.0, 9.2), xytext=(15.0, 5.5), color="white", fontsize=8.2, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.2})
    ax.annotate("S2 · 300 μs\n(9.2 mW)", xy=(0.3, 9.2), xytext=(0.025, 13.5), color="#fde68a", fontsize=8.2, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "#fde68a", "lw": 1.2})
    ax.set_xscale("log")
    ax.set_xlim(0.01, 100.0)
    ax.set_ylim(1.0, 20.0)
    ax.set_xlabel("Laser pulse width (ms, log scale)")
    ax.set_ylabel("Reported laser power (mW)")
    ax.set_title("A. MoSe$_2$ Peak Temperature & Iso-T Recovery Curve")
    ax.legend(loc="lower left", fontsize=7.6)
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label("End-of-pulse hole-center T (K)", fontsize=8.6)

    # Panel B: Trade-off across pulse width at fixed 9.2 mW (center vs support rim vs in-film gradient)
    ax2 = axes[1]
    idx_92 = int(np.argmin(np.abs(p_arr - 9.2)))
    ax2.semilogx(pw_ms, t_grid[:, idx_92] - 298.0, "-o", color=PALETTE["s2_10"], lw=2.3, ms=4.2,
                 label="Hole center rise ΔT(0)")
    ax2.semilogx(pw_ms, t_supp[:, idx_92] - 298.0, "-s", color=PALETTE["s2_300"], lw=2.1, ms=4.0,
                 label="SiN$_x$ support rim rise ΔT(R$^+$)")
    ax2.semilogx(pw_ms, dt_film[:, idx_92], "-^", color=PALETTE["accent"], lw=2.0, ms=4.0,
                 label="Suspended film gradient ΔT_film = T(0) − T(R$^-$)")
    ax2.axvline(0.3, color=PALETTE["s2_300"], ls="--", lw=1.2)
    ax2.axvline(10.0, color=PALETTE["s2_10"], ls="--", lw=1.2)
    ax2.text(0.33, 215, "300 μs", color=PALETTE["s2_300"], fontsize=8.3, fontweight="bold")
    ax2.text(11.0, 215, "10 ms", color=PALETTE["s2_10"], fontsize=8.3, fontweight="bold")
    ax2.set_xlabel("Laser pulse width (ms, log scale)")
    ax2.set_ylabel("Temperature rise / gradient at 9.2 mW (K)")
    ax2.set_title("B. Thermal Decoupling Across Pulse Width (9.2 mW)")
    ax2.set_xlim(0.01, 100.0)
    ax2.set_ylim(0, 265)
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out

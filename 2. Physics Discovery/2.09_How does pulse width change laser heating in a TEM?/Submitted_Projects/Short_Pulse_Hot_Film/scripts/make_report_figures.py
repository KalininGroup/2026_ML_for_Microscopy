"""Figures for the 2-page report (docs/report.tex), in the Team One brand style.

Run from the repo root:  .venv/bin/python scripts/make_report_figures.py [--n-samples 80]
Writes docs/figures/report_fig1_thermal.png and docs/figures/report_fig2_movies_map.png
and prints every number drawn in the figures so the captions can be checked against them.
Needs Movies S1/S2 in data/movies (python -m mic3.cli --download-movies fetches them).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

from mic3.data import resolve_data_dir, resolve_starter_file  # noqa: E402
from mic3.movies import analyze_movies  # noqa: E402
from mic3.thermal import (  # noqa: E402
    GeometryParams,
    MaterialParams,
    calibrate_eels_cw,
    compute_operating_map,
    run_uncertainty_ensemble,
    solve_2d_pde,
    solve_2d_steady_state_center,
)

OUT = Path("docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- Team One tokens (Paper theme)
PAPER, INK, MUTED, RULE = "#F4F2EC", "#0E110F", "#565C58", "#D6D2C7"
GREEN, GREEN_TINT, OCHRE, SLATE = "#1F5A3D", "#DDE7DF", "#9A5B12", "#35557A"
CM_INK = LinearSegmentedColormap.from_list("ink", [PAPER, "#D6D4CC", "#8F9590", "#2E3430"])

for f in list(Path.home().glob(".local/share/fonts/geist/*.otf")) + list(
        Path.home().glob(".local/share/fonts/newsreader/Newsreader16pt-*.ttf")):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": "Geist", "font.size": 7.5,
    "axes.labelsize": 7.5, "axes.titlesize": 7.5, "axes.titleweight": "medium",
    "axes.labelcolor": MUTED, "axes.edgecolor": RULE, "axes.linewidth": 0.6,
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 4,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.minor.size": 1, "ytick.minor.size": 1, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "figure.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "legend.frameon": False, "legend.fontsize": 6.5,
    "mathtext.fontset": "custom", "mathtext.it": "Newsreader 16pt:italic", "mathtext.rm": "Geist",
})


def panel(ax, letter, title):
    ax.set_title(f"({letter})  {title}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    d_dir = resolve_data_dir()
    eels_csv = resolve_starter_file("figure-s10-cw-mose2-eels.csv", d_dir)
    geom = GeometryParams()
    mat_cal, cal = calibrate_eels_cw(eels_csv, geom, MaterialParams())

    r_s1 = solve_2d_pde("graphene", 9.2, 10000.0, 298.0, True, geom, mat_cal, t_end_s=30e-3)
    r10 = solve_2d_pde("MoSe2", 9.2, 10000.0, 298.0, True, geom, mat_cal, t_end_s=30e-3)
    r300 = solve_2d_pde("MoSe2", 9.2, 300.0, 298.0, True, geom, mat_cal, t_end_s=30e-3)
    cw = solve_2d_steady_state_center("MoSe2", 9.2, 298.0, True, geom, mat_cal)
    ens = run_uncertainty_ensemble(eels_csv, geom, MaterialParams(), n_samples=args.n_samples, seed=args.seed)

    # ============================================================ FIG 1: thermal model
    fig, axs = plt.subplots(1, 4, figsize=(7.3, 1.6), gridspec_kw={"wspace": 0.42, "width_ratios": [1, 1.25, 0.8, 1.15]})

    ax = axs[0]
    P = np.array(cal.powers_mw)
    ax.plot(P, cal.modeled_temp_k, color=GREEN, lw=1.3, label="model")
    ax.scatter(P, cal.inferred_temp_k, s=12, facecolor=PAPER, edgecolor=INK, lw=0.7, zorder=3, label="EELS")
    ax.set_xlabel("CW laser power (mW)")
    ax.set_ylabel("temperature (K)")
    ax.legend(loc="upper left", handlelength=1.2)
    panel(ax, "a", "CW calibration")

    ax = axs[1]
    for res, col, lw, lab in ((r10, OCHRE, 1.3, "MoSe$_2$, 10 ms"), (r300, GREEN, 1.4, "MoSe$_2$, 300 µs"),
                              (r_s1, SLATE, 0.9, "graphene, 10 ms")):
        t_us = res.times_s * 1e6
        m = t_us >= 0.05
        ax.plot(t_us[m], res.t_center_k[m], color=col, lw=lw, label=lab)
        ax.plot(res.pulse_width_us, res.t_end_center_k, "o", ms=3, color=col)
    ax.axhline(cw, color=MUTED, lw=0.6, ls=(0, (3, 2)))
    ax.text(0.07, cw + 9, f"CW steady state {cw:.0f} K", color=MUTED, fontsize=6, ha="left")
    ax.set_xscale("log")
    ax.set_xlim(0.05, 3e4)
    ax.set_ylim(290, 615)
    ax.set_xlabel("time since pulse start (µs)")
    ax.set_ylabel("center temperature (K)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 0.81), handlelength=0.8, handletextpad=0.3, labelspacing=0.2, borderpad=0.2, fontsize=5.2)
    panel(ax, "b", "Heating and cooling at 9.2 mW")

    ax = axs[2]
    t10 = np.array([r["t_end_center_k"] for r in ens["marginal"]["S2_mose2_9.2mW_10ms"]["samples"]])
    t3 = np.array([r["t_end_center_k"] for r in ens["marginal"]["S2_mose2_9.2mW_300us"]["samples"]])
    for a, b in zip(t10, t3):
        ax.plot([0, 1], [a, b], color=INK, lw=0.35, alpha=0.18)
    ax.scatter(np.zeros_like(t10), t10, s=4, color=OCHRE, zorder=3)
    ax.scatter(np.ones_like(t3), t3, s=4, color=GREEN, zorder=3)
    ax.plot([0, 1], [np.median(t10), np.median(t3)], color=INK, lw=1.3)
    ax.set_xticks([0, 1], ["10 ms", "300 µs"])
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylabel("end-of-pulse center T (K)")
    panel(ax, "c", f"{len(t10)} paired draws")

    ax = axs[3]
    rh = geom.hole_radius_m * 1e6
    ax.axvspan(0.03, rh, color=GREEN_TINT, lw=0)
    ax.axvline(rh, color=MUTED, lw=0.6, ls=(0, (3, 2)))
    for res, col, lab in ((r10, OCHRE, "10 ms"), (r300, GREEN, "300 µs")):
        r_um = np.maximum(res.r_m * 1e6, 0.03)
        ax.plot(r_um, res.t_profile_end_k, color=col, lw=1.3, label=lab)
    ax.text(0.04, 300, "suspended film", color=GREEN, fontsize=6)
    ax.text(4.0, 515, "SiN$_x$ support", color=MUTED, fontsize=6)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 250)
    ax.set_ylim(290, 545)
    ax.set_xlabel("distance from hole center (µm)")
    ax.set_ylabel("temperature at pulse end (K)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.12), handlelength=1.2)
    panel(ax, "d", "Radial profile, MoSe$_2$")
    fig.savefig(OUT / "report_fig1_thermal.png")
    plt.close(fig)

    p = ens["paired"]
    print("FIG1 a: EELS slope (origin) %.2f K/mW, model %.2f K/mW, c_cal %.3f, RMSE %.1f K, LOO %.1f K"
          % (cal.eels_slope_origin_k_per_mw, cal.model_slope_k_per_mw, cal.fitted_calibration_factor, cal.rmse_k, cal.loo_cv_rmse_k))
    print("FIG1 b: T_end S1 10ms %.1f, S2 10ms %.1f, S2 300us %.1f, CW %.1f K" % (r_s1.t_end_center_k, r10.t_end_center_k, r300.t_end_center_k, cw))
    print("FIG1 c: medians 10ms %.1f, 300us %.1f; paired center reduction p50 %.1f [%.1f-%.1f]; cooler in %d/%d; retained %.3f"
          % (np.median(t10), np.median(t3), p["center_reduction_10ms_minus_300us_k"]["p50"], p["center_reduction_10ms_minus_300us_k"]["p10"],
             p["center_reduction_10ms_minus_300us_k"]["p90"], int(round(p["frac_draws_300us_cooler_than_10ms"] * len(t10))), len(t10),
             p["retained_temp_rise_fraction"]["p50"]))
    print("FIG1 d: nominal dT_film 10ms %.1f, 300us %.1f; dT_contact 10ms %.1f, 300us %.1f K"
          % (r10.delta_t_film_k, r300.delta_t_film_k, r10.delta_t_contact_k, r300.delta_t_contact_k))

    # ============================================================ FIG 2: movies + design map
    mv = analyze_movies(d_dir, download_if_missing=False)
    op = compute_operating_map(mat_cal, geom, substrate="MoSe2")
    fig, axs = plt.subplots(1, 4, figsize=(7.3, 1.55), gridspec_kw={"wspace": 0.45, "width_ratios": [0.85, 1.0, 1.05, 1.35]})

    ax = axs[0]
    x0, y0, x1, y1 = mv.s1_roi_box
    roi = mv.s1_frame_92[y0:y1, x0:x1]
    roi = roi.mean(axis=2) if roi.ndim == 3 else roi
    ax.imshow(roi, cmap="gray", interpolation="bilinear")
    sb_nm = 1.0
    sb_px = sb_nm / mv.s1_scale_nm_per_px
    h, w = roi.shape
    ax.plot([w * 0.06, w * 0.06 + sb_px], [h * 0.9, h * 0.9], color=PAPER, lw=2)
    ax.text(w * 0.06, h * 0.84, "1 nm", color=PAPER, fontsize=6)
    lp = mv.s1_line_profile
    if lp is not None:
        (ax_, ay_), (bx_, by_) = lp.line_start_xy, lp.line_end_xy
        ax.plot([ax_ - x0, bx_ - x0], [ay_ - y0, by_ - y0], color=GREEN, lw=0.9)
    ax.set_axis_off()
    panel(ax, "a", "Movie S1, 9.2 mW")

    ax = axs[1]
    ax.plot(lp.distances_nm, lp.intensity, color=INK, lw=0.9)
    ax.plot(lp.peak_positions_nm, np.interp(lp.peak_positions_nm, lp.distances_nm, lp.intensity), "o", ms=3, color=GREEN)
    ax.set_xlabel("distance along line (nm)")
    ax.set_ylabel("intensity (a.u.)")
    panel(ax, "b", f"Fringes, mean {lp.mean_spacing_nm:.2f} nm")

    ax = axs[2]
    for ctr, col, lab, off in ((mv.s1_controls, GREEN, "S1", -0.12), (mv.s2_controls, OCHRE, "S2", 0.12)):
        base = ctr[0].fft_snr
        xs = np.arange(len(ctr)) + off
        ys = np.array([c.fft_snr for c in ctr]) / base
        lo = ys - np.array([c.roi_shift_snr_min for c in ctr]) / base
        hi = np.array([c.roi_shift_snr_max for c in ctr]) / base - ys
        ax.errorbar(xs, ys, yerr=[np.maximum(lo, 0), np.maximum(hi, 0)], fmt="o", ms=2.6, color=col, elinewidth=0.6, capsize=0, label=lab)
    ax.axhline(1.0, color=MUTED, lw=0.5, ls=(0, (3, 2)))
    ax.set_xticks(range(len(mv.s1_controls)), [str(c.frame_index) for c in mv.s1_controls])
    ax.set_xlabel("frame (0: 0 mW; 75: 8.9 mW; 76–80: 9.2 mW)", fontsize=6.2)
    ax.set_ylabel("SNR / frame 0")
    ax.set_yscale("log")
    ax.set_ylim(0.6, 16)
    ax.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.minorticks_off()
    ax.legend(loc="upper left", handlelength=0.8, ncol=2, columnspacing=0.8)
    panel(ax, "c", "Registered periodicity")

    ax = axs[3]
    pw_ms = np.array(op["pulse_widths_us"]) * 1e-3
    Pm = np.array(op["powers_mw"])
    Tg = np.array(op["t_center_k"]).T
    f = RegularGridInterpolator((Pm, np.log10(pw_ms)), Tg)
    xx = np.linspace(np.log10(pw_ms[0]), np.log10(pw_ms[-1]), 300)
    yy = np.linspace(Pm[0], Pm[-1], 240)
    X, Y = np.meshgrid(xx, yy)
    Z = f(np.stack([Y.ravel(), X.ravel()], 1)).reshape(Y.shape)
    im = ax.pcolormesh(10 ** X, Y, Z, cmap=CM_INK, vmin=298, vmax=780, shading="auto", rasterized=True)
    ax.contour(10 ** X, Y, Z, levels=[400, 500, 600, 700], colors=[PAPER], linewidths=0.5)
    iso = np.array([np.nan if v is None else v for v in op["p_iso_nominal_mw"]], dtype=float)
    ok = np.isfinite(iso) & (iso <= Pm[-1])
    ax.plot(pw_ms[ok], iso[ok], color=GREEN, lw=1.2, ls=(0, (4, 2)), label="matches 10 ms peak")
    ax.plot([10.0], [9.2], "o", ms=4, color=OCHRE)
    ax.plot([0.3], [9.2], "o", ms=4, color=GREEN)
    ax.text(10.0, 10.4, "10 ms", color=OCHRE, fontsize=6, ha="center")
    ax.text(0.3, 7.4, "300 µs", color=GREEN, fontsize=6, ha="center")
    ax.set_xscale("log")
    ax.set_xlabel("pulse width (ms)")
    ax.set_ylabel("laser power (mW)")
    ax.legend(loc="lower left", handlelength=1.6, labelcolor=GREEN)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.5, length=1.5)
    cb.set_label("end-of-pulse center T (K)", fontsize=6)
    panel(ax, "d", "Design map, MoSe$_2$")
    fig.savefig(OUT / "report_fig2_movies_map.png")
    plt.close(fig)

    i300 = int(np.argmin(np.abs(np.array(op["pulse_widths_us"]) - 300.0)))
    print("FIG2 a: S1 ROI %s px, scale %.4f nm/px, 1 nm bar = %.1f px" % (roi.shape, mv.s1_scale_nm_per_px, sb_px))
    print("FIG2 b: peaks %s nm, spacings %s nm, mean %.3f nm; ROI FFT d %.3f nm (dk %.3f /nm)"
          % ([round(x, 2) for x in lp.peak_positions_nm], [round(x, 2) for x in lp.spacings_nm], lp.mean_spacing_nm, mv.s1_fft_d_nm, mv.s1_fft_dk_inv_nm))
    print("FIG2 c: S1 SNR %s" % [round(c.fft_snr, 1) for c in mv.s1_controls])
    print("FIG2 c: S2 SNR %s" % [round(c.fft_snr, 1) for c in mv.s2_controls])
    print("FIG2 c: S1 f80/f0 %.2f (9.2 mW median %.2f); S2 f80/f0 %.2f" % (mv.s1_frame80_over_frame0_ratio, mv.s1_9p2_median_over_frame0_ratio, mv.s2_frame80_over_frame0_ratio))
    print("FIG2 d: target %.1f K; iso power at %.0f us = %.2f mW; pulse widths %.0f-%.0f us, powers %.0f-%.0f mW"
          % (op["target_9p2mW_10ms_t_k"], op["pulse_widths_us"][i300], op["p_iso_nominal_mw"][i300], op["pulse_widths_us"][0], op["pulse_widths_us"][-1], Pm[0], Pm[-1]))
    print("FIG2 d: iso band k_SiNx 10 / 2.5 W/mK at that width: %.2f / %.2f mW" % (op["p_iso_k_sinx_10_mw"][i300], op["p_iso_k_sinx_2p5_mw"][i300]))


if __name__ == "__main__":
    main()

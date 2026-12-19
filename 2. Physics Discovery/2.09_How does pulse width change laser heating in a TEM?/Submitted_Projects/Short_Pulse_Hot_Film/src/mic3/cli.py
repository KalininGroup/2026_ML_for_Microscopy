"""Single-command CLI for Challenge 2.9: Laser Heating in a TEM (Waviks, Inc.).

Usage examples:
    # Full submission run (checks + 3 mandatory cases + paired MC + 2D stretch + operating map + movies):
    python -m mic3.cli --download-movies

    # Custom pulse simulation with adjustable power and pulse width:
    python -m mic3.cli --substrate MoSe2 --power-mw 12.0 --pulse-width-us 500
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mic3.data import resolve_data_dir, resolve_starter_file
from mic3.movies import analyze_movies
from mic3.plotting import (
    plot_checks_and_calibration,
    plot_hero_summary,
    plot_operating_design_map,
    plot_pulsed_cases,
    plot_spatial_stretch_and_sensitivity,
    plot_tem_movie_annotations,
)
from mic3.thermal import (
    GeometryParams,
    MaterialParams,
    calibrate_eels_cw,
    compute_operating_map,
    hole_beam_overlap_fraction,
    result_to_summary_dict,
    run_arrhenius_sensitivity,
    run_oat_sensitivity,
    run_uncertainty_ensemble,
    solve_2d_pde,
    solve_2d_steady_state_center,
    verify_production_solver_checks,
)


def _compute_equilibration_and_dwell(res, cw_center_k: float) -> dict:
    """Quantify whether center T levels off vs. CW steady state and high-T dwell durations."""
    t = res.times_s
    T = res.t_center_k
    t_end = float(res.t_end_center_k)
    dt_end = t_end - float(res.t0_k)
    dt_cw = float(cw_center_k) - float(res.t0_k)
    frac_cw_pct = 100.0 * dt_end / dt_cw if dt_cw > 0 else 0.0

    dt_steps = np.diff(t)
    t_mid = 0.5 * (T[:-1] + T[1:])
    dwell_400_us = float(np.sum(dt_steps[t_mid >= 400.0]) * 1e6)
    dwell_450_us = float(np.sum(dt_steps[t_mid >= 450.0]) * 1e6)

    pw_s = float(res.pulse_width_us) * 1e-6
    idx_end = int(np.argmin(np.abs(t - pw_s)))
    prev = max(0, idx_end - 1)
    dt_local = max(float(t[idx_end] - t[prev]), 1e-12)
    end_slope_k_per_ms = float((T[idx_end] - T[prev]) / (dt_local * 1e3))

    return {
        "t_end_center_k": round(t_end, 2),
        "cw_steady_state_k": round(float(cw_center_k), 2),
        "pct_of_cw_steady_state": round(frac_cw_pct, 1),
        "end_of_pulse_slope_k_per_ms": round(end_slope_k_per_ms, 2),
        "dwell_ge_400k_us": round(dwell_400_us, 1),
        "dwell_ge_450k_us": round(dwell_450_us, 1),
    }


def run_full_pipeline(
    data_dir: Path | str | None = None,
    output_dir: Path | str = "results",
    n_samples: int = 80,
    seed: int = 42,
    download_movies: bool = False,
) -> dict:
    """Execute complete calibrated Challenge 2.9 physics + movie analysis and generate all artifacts."""
    d_dir = Path(data_dir) if data_dir is not None else resolve_data_dir()
    out_dir = Path(output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    eels_csv = resolve_starter_file("figure-s10-cw-mose2-eels.csv", d_dir)
    geom = GeometryParams()
    base_mat = MaterialParams()

    # Check 2: CW EELS calibration + LOO-CV
    mat_cal, calib = calibrate_eels_cw(eels_csv, geom, base_mat)

    # Check 1: Zero-power baseline executing the full production matrix solver
    res_zero = solve_2d_pde("MoSe2", 0.0, 10000.0, 298.0, True, geom, mat_cal, case_name="zero_power_baseline")
    zero_drift = float(
        max(
            abs(res_zero.t_center_k - res_zero.t0_k).max(),
            abs(res_zero.t_0d_k - res_zero.t0_k).max(),
        )
    )

    # Mandatory three pulsed cases (T0 = 298 K, common 30 ms horizon, fixed-composition first pass)
    res_s1 = solve_2d_pde("graphene", 9.2, 10000.0, 298.0, True, geom, mat_cal, t_end_s=30e-3, case_name="S1_graphene_9.2mW_10ms")
    res_s2_10 = solve_2d_pde("MoSe2", 9.2, 10000.0, 298.0, True, geom, mat_cal, t_end_s=30e-3, case_name="S2_mose2_9.2mW_10ms")
    res_s2_300 = solve_2d_pde("MoSe2", 9.2, 300.0, 298.0, True, geom, mat_cal, t_end_s=30e-3, case_name="S2_mose2_9.2mW_300us")

    # CW steady-state reference & high-T dwell durations (answers whether temperature levels off)
    cw_gr_k = solve_2d_steady_state_center("graphene", 9.2, 298.0, True, geom, mat_cal)
    cw_mose2_k = solve_2d_steady_state_center("MoSe2", 9.2, 298.0, True, geom, mat_cal)
    equilibration_and_dwell = {
        res_s1.case_name: _compute_equilibration_and_dwell(res_s1, cw_gr_k),
        res_s2_10.case_name: _compute_equilibration_and_dwell(res_s2_10, cw_mose2_k),
        res_s2_300.case_name: _compute_equilibration_and_dwell(res_s2_300, cw_mose2_k),
    }

    # Production solver numerical checks, ablations, beam-offset, calibration-transfer stress test
    validation = verify_production_solver_checks(mat_cal, geom)

    # Constrained paired Monte Carlo uncertainty ensemble & OAT sensitivity
    ensemble = run_uncertainty_ensemble(eels_csv, geom, base_mat, n_samples=n_samples, seed=seed)
    oat_rows = run_oat_sensitivity(eels_csv, geom, base_mat)
    arr_rows = run_arrhenius_sensitivity(res_s1, res_s2_10, res_s2_300)

    # Waviks 2D Pulse-Width x Power Operating Design Map
    op_map = compute_operating_map(mat_cal, geom, substrate="MoSe2")

    # Registered TEM movie analysis with controls & ROI sensitivity
    movie_res = analyze_movies(d_dir, download_if_missing=download_movies)

    # Generate all 6 publication-grade figures (Hero + Fig 1..5)
    fig0 = plot_hero_summary(
        res_s1, res_s2_10, res_s2_300, ensemble, op_map, movie_res, fig_dir / "fig0_hero_summary.png"
    )
    fig1 = plot_checks_and_calibration(calib, res_zero, fig_dir / "fig1_cw_eels_calibration.png")
    fig2 = plot_pulsed_cases(res_s1, res_s2_10, res_s2_300, ensemble, fig_dir / "fig2_pulsed_heating_cooling.png")
    fig3 = plot_spatial_stretch_and_sensitivity(
        res_s1, res_s2_10, res_s2_300, ensemble, oat_rows, fig_dir / "fig3_2d_spatial_profile_stretch.png"
    )
    fig4 = plot_tem_movie_annotations(movie_res, fig_dir / "fig4_tem_movie_annotations.png")
    fig5 = plot_operating_design_map(op_map, fig_dir / "fig5_operating_design_map.png")

    marg_compact = {
        k: {kk: vv for kk, vv in v.items() if kk != "samples"}
        for k, v in ensemble["marginal"].items()
    }
    paired_compact = {
        k: v for k, v in ensemble["paired"].items() if not k.startswith("raw_")
    }
    lp = movie_res.s1_line_profile

    summary = {
        "challenge": "2.9 Laser Heating in a TEM (Waviks, Inc.)",
        "team": "TEAM ONE",
        "config": {"n_samples": n_samples, "seed": seed, "data_dir": str(d_dir)},
        "geometry": {
            "wavelength_nm": geom.wavelength_nm,
            "spot_wa_um": geom.spot_wa_m * 1e6,
            "spot_wb_um": geom.spot_wb_m * 1e6,
            "hole_diameter_um": 2.0 * geom.hole_radius_m * 1e6,
            "hole_pitch_um": geom.hole_pitch_m * 1e6,
            "sinx_thickness_nm": geom.sinx_thickness_m * 1e9,
            "window_size_um": 2.0 * geom.window_radius_m * 1e6,
            "hole_porosity": round(geom.hole_porosity, 4),
            "hole_beam_overlap_fraction": round(hole_beam_overlap_fraction(geom), 5),
        },
        "checks": {
            "zero_power_max_drift_k": zero_drift,
        },
        "validation": validation,
        "eels_calibration": asdict(calib),
        "cases_nominal": {
            res_s1.case_name: result_to_summary_dict(res_s1),
            res_s2_10.case_name: result_to_summary_dict(res_s2_10),
            res_s2_300.case_name: result_to_summary_dict(res_s2_300),
        },
        "thermal_equilibration_and_dwell": equilibration_and_dwell,
        "marginal_uncertainty_10_90": marg_compact,
        "paired_pulse_width_effect": paired_compact,
        "oat_sensitivity_s2_300us": oat_rows,
        "exploratory_arrhenius_sensitivity": arr_rows,
        "operating_map_summary": {
            "substrate": op_map["substrate"],
            "target_9p2mW_10ms_t_k": round(float(op_map["target_9p2mW_10ms_t_k"]), 2),
            "pulse_widths_us": [round(x, 1) for x in op_map["pulse_widths_us"]],
            "p_iso_nominal_mw": [round(x, 2) if x == x else None for x in op_map["p_iso_nominal_mw"]],
        },
        "movies": {
            "movies_available": movie_res.movies_available,
            "s1_scale_nm_per_px": round(movie_res.s1_scale_nm_per_px, 5),
            "s2_scale_nm_per_px": round(movie_res.s2_scale_nm_per_px, 5),
            "s1_fft_d_nm": round(movie_res.s1_fft_d_nm, 4) if movie_res.movies_available else None,
            "s1_fft_snr": round(movie_res.s1_fft_snr, 2) if movie_res.movies_available else None,
            "s1_fft_dk_inv_nm": round(movie_res.s1_fft_dk_inv_nm, 3) if movie_res.movies_available else None,
            "s2_fft_d_nm": round(movie_res.s2_fft_d_nm, 4) if movie_res.movies_available else None,
            "s2_fft_snr": round(movie_res.s2_fft_snr, 2) if movie_res.movies_available else None,
            "s1_frame80_over_frame0_ratio": round(movie_res.s1_frame80_over_frame0_ratio, 3) if movie_res.movies_available else None,
            "s1_9p2_median_over_frame0_ratio": round(movie_res.s1_9p2_median_over_frame0_ratio, 3) if movie_res.movies_available else None,
            "s2_frame80_over_frame0_ratio": round(movie_res.s2_frame80_over_frame0_ratio, 3) if movie_res.movies_available else None,
            "s2_9p2_median_over_frame0_ratio": round(movie_res.s2_9p2_median_over_frame0_ratio, 3) if movie_res.movies_available else None,
            "s1_controls": [asdict(c) for c in movie_res.s1_controls],
            "s2_controls": [asdict(c) for c in movie_res.s2_controls],
            "s1_line_peaks_nm": [round(x, 3) for x in lp.peak_positions_nm] if lp else [],
            "s1_line_spacings_nm": [round(x, 3) for x in lp.spacings_nm] if lp else [],
            "s1_line_mean_nm": round(lp.mean_spacing_nm, 3) if lp else None,
        },
        "artifacts": {
            "fig0_hero": str(fig0),
            "fig1": str(fig1),
            "fig2": str(fig2),
            "fig3": str(fig3),
            "fig4": str(fig4) if fig4 else None,
            "fig5_design_map": str(fig5),
        },
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["artifacts"]["summary_json"] = str(summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Challenge 2.9: Transient 0D/2D laser-heating model in a TEM (Waviks, Inc.)."
    )
    parser.add_argument("--substrate", choices=["graphene", "MoSe2"], default=None,
                        help="Run a custom single-pulse simulation (omit to run full analysis).")
    parser.add_argument("--power-mw", type=float, default=9.2,
                        help="Nominal pulse-on laser power in mW (default: 9.2).")
    parser.add_argument("--pulse-width-us", type=float, default=300.0,
                        help="Laser pulse width in microseconds (default: 300; use 10000 for 10 ms).")
    parser.add_argument("--t0-k", type=float, default=298.0,
                        help="Starting temperature in K (default: 298.0).")
    parser.add_argument("--beam-offset-um", type=float, default=0.0,
                        help="Lateral beam misalignment from hole center in micrometers (default: 0.0).")
    parser.add_argument("--bare", action="store_true",
                        help="Omit amorphous WSe_x precursor layer (bare substrate only).")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override data directory.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Output directory.")
    parser.add_argument("--n-samples", type=int, default=80, help="Paired Monte Carlo draws.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--download-movies", action="store_true", help="Download Movies S1/S2 from Figshare if absent.")
    args = parser.parse_args()

    d_dir = args.data_dir if args.data_dir is not None else resolve_data_dir()
    eels_csv = resolve_starter_file("figure-s10-cw-mose2-eels.csv", d_dir)

    if args.substrate is not None:
        geom = GeometryParams()
        mat_cal, calib = calibrate_eels_cw(eels_csv, geom, MaterialParams())
        res = solve_2d_pde(
            substrate=args.substrate,
            power_mw=args.power_mw,
            pulse_width_us=args.pulse_width_us,
            t0_k=args.t0_k,
            has_precursor=not args.bare,
            geom=geom,
            mat=mat_cal,
            beam_offset_m=args.beam_offset_um * 1e-6,
        )
        print(json.dumps({
            "fitted_calibration_factor": round(calib.fitted_calibration_factor, 4),
            "simulation": result_to_summary_dict(res),
        }, indent=2))
        return

    summary = run_full_pipeline(
        data_dir=d_dir,
        output_dir=args.output_dir,
        n_samples=args.n_samples,
        seed=args.seed,
        download_movies=args.download_movies,
    )
    pr = summary["paired_pulse_width_effect"]
    eq = summary["thermal_equilibration_and_dwell"]
    print(json.dumps({
        "eels_slope_K_per_mW": round(summary["eels_calibration"]["eels_slope_origin_k_per_mw"], 2),
        "model_slope_K_per_mW": round(summary["eels_calibration"]["model_slope_k_per_mw"], 2),
        "eels_loo_cv_rmse_K": round(summary["eels_calibration"]["loo_cv_rmse_k"], 2),
        "zero_power_drift_K": summary["checks"]["zero_power_max_drift_k"],
        "paired_10ms_minus_300us_center_K": [
            round(pr["center_reduction_10ms_minus_300us_k"]["p10"], 1),
            round(pr["center_reduction_10ms_minus_300us_k"]["p50"], 1),
            round(pr["center_reduction_10ms_minus_300us_k"]["p90"], 1),
        ],
        "paired_retained_rise_pct": [
            round(pr["retained_temp_rise_fraction"]["p10"] * 100, 1),
            round(pr["retained_temp_rise_fraction"]["p50"] * 100, 1),
            round(pr["retained_temp_rise_fraction"]["p90"] * 100, 1),
        ],
        "mose2_10ms_pct_cw": eq["S2_mose2_9.2mW_10ms"]["pct_of_cw_steady_state"],
        "mose2_300us_pct_cw": eq["S2_mose2_9.2mW_300us"]["pct_of_cw_steady_state"],
        "s2_300us_film_drop_10_90_K": [
            round(summary["marginal_uncertainty_10_90"]["S2_mose2_9.2mW_300us"]["delta_t_film_k"]["p10"], 1),
            round(summary["marginal_uncertainty_10_90"]["S2_mose2_9.2mW_300us"]["delta_t_film_k"]["p50"], 1),
            round(summary["marginal_uncertainty_10_90"]["S2_mose2_9.2mW_300us"]["delta_t_film_k"]["p90"], 1),
        ],
        "artifacts": summary["artifacts"],
    }, indent=2))


if __name__ == "__main__":
    main()

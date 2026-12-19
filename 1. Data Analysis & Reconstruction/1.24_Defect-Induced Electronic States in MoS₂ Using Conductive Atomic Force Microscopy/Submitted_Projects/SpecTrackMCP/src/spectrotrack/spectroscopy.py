"""Cycle 4: Uncertainty-quantified I-V, exact heteroscedastic GP dI/dV, Feenstra LDOS, and sweep hysteresis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.signal import savgol_filter

from . import DatasetCube
from .detect_track import DetectedDefect


@dataclass
class DefectSpectrum:
    """Complete uncertainty-quantified electronic spectroscopy for one defect."""

    defect_id: str
    bias_grid_v: np.ndarray              # Dense evaluation grid (sorted ascending)
    raw_biases_v: np.ndarray             # Unique experimental biases (sorted ascending)
    # Empirical measurements per unique bias
    i_def_mean_a: np.ndarray
    i_def_std_a: np.ndarray
    i_bg_mean_a: np.ndarray
    i_bg_std_a: np.ndarray
    i_excess_mean_a: np.ndarray
    i_excess_std_a: np.ndarray
    sat_fraction: np.ndarray
    reliability_flags: list
    # GP smooth I(V) and exact analytical derivative dI/dV(V) on dense bias_grid_v
    gp_i_def_a: np.ndarray
    gp_i_def_std_a: np.ndarray
    gp_didv_def_s: np.ndarray            # Conductance in Siemens (A/V)
    gp_didv_def_std_s: np.ndarray
    gp_i_bg_a: np.ndarray
    gp_i_bg_std_a: np.ndarray
    gp_didv_bg_s: np.ndarray
    gp_didv_bg_std_s: np.ndarray
    # Broadened Feenstra Normalized Differential Conductance (LDOS proxy)
    feenstra_def: np.ndarray
    feenstra_bg: np.ndarray
    # Baseline derivatives on raw_biases_v for ablation comparisons
    savgol_didv_def_s: np.ndarray
    findiff_didv_def_s: np.ndarray
    # Valid (unsaturated) bias mask on dense grid
    valid_grid_mask: np.ndarray
    gp_lengthscale_v: float
    # Dedicated GP on row-matched excess current I_def - I_bg (preserves pA-scale mid-gap precision!)
    gp_i_excess_a: np.ndarray
    gp_i_excess_std_a: np.ndarray
    gp_didv_excess_s: np.ndarray
    gp_didv_excess_std_s: np.ndarray
    dc_offset_a: float = 0.0


def fit_heteroscedastic_gp_with_derivative(
    x_train: np.ndarray,
    y_train: np.ndarray,
    y_std: np.ndarray,
    x_eval: np.ndarray,
    min_lengthscale: float = 0.18,
    max_lengthscale: float = 1.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit an RBF Gaussian Process with heteroscedastic noise and compute exact analytical dY/dX.

    Returns:
        y_mean, y_post_std, dy_mean, dy_post_std, fitted_lengthscale
    """
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    s_tr = np.asarray(y_std, dtype=np.float64)
    x_ev = np.asarray(x_eval, dtype=np.float64)

    if x_tr.size < 4:
        zeros = np.zeros_like(x_ev)
        return zeros, np.ones_like(x_ev), zeros, np.ones_like(x_ev), 0.3

    # Normalize y to unit scale for numerically rock-solid Cholesky & MLL optimization
    y_scale = float(np.max(np.abs(y_tr)))
    if y_scale < 1e-18:
        y_scale = 1e-12
    yn = y_tr / y_scale
    sn = np.maximum(s_tr / y_scale, 1e-3)

    d2_tr = (x_tr[:, None] - x_tr[None, :]) ** 2

    def neg_log_marginal_likelihood(params):
        log_sf, log_ell, log_jit = params
        sf2 = np.exp(2.0 * log_sf)
        ell2 = np.exp(2.0 * log_ell)
        jit2 = np.exp(2.0 * log_jit)
        K = sf2 * np.exp(-0.5 * d2_tr / ell2) + np.diag(sn ** 2 + jit2)
        try:
            c, low = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e12
        alpha = cho_solve((c, low), yn)
        nll = 0.5 * float(np.dot(yn, alpha)) + float(np.sum(np.log(np.diag(c)))) + 0.5 * x_tr.size * np.log(2.0 * np.pi)
        # Weak prior keeping lengthscale physically sensible relative to 0.1 V spacing
        nll += 0.15 * ((log_ell - np.log(0.28)) ** 2)
        return nll

    bounds = [
        (np.log(0.05), np.log(10.0)),
        (np.log(min_lengthscale), np.log(max_lengthscale)),
        (np.log(1e-4), np.log(0.25)),
    ]
    res = minimize(
        neg_log_marginal_likelihood,
        x0=np.array([np.log(1.0), np.log(0.28), np.log(0.01)]),
        method="L-BFGS-B",
        bounds=bounds,
    )
    sf2 = float(np.exp(2.0 * res.x[0]))
    ell = float(np.exp(res.x[1]))
    ell2 = ell * ell
    jit2 = float(np.exp(2.0 * res.x[2]))

    K = sf2 * np.exp(-0.5 * d2_tr / ell2) + np.diag(sn ** 2 + jit2)
    c, low = cho_factor(K, lower=True)
    alpha = cho_solve((c, low), yn)

    # Predictive mean and std for Y(x_eval)
    diff = x_ev[:, None] - x_tr[None, :]
    K_s = sf2 * np.exp(-0.5 * (diff ** 2) / ell2)
    y_mean_n = K_s @ alpha
    v_y = cho_solve((c, low), K_s.T)
    y_var_n = np.maximum(sf2 - np.sum(K_s * v_y.T, axis=1), 1e-10)

    # Exact analytical derivative covariance:
    # d/dx_eval k(x_eval, x_tr) = -((x_eval - x_tr) / ell^2) * k(x_eval, x_tr)
    # d^2 / (dx1 dx2) k(x, x) = sf2 / ell^2
    K_ds = -(diff / ell2) * K_s
    dy_mean_n = K_ds @ alpha
    v_dy = cho_solve((c, low), K_ds.T)
    dy_var_n = np.maximum((sf2 / ell2) - np.sum(K_ds * v_dy.T, axis=1), 1e-10)

    return (
        y_mean_n * y_scale,
        np.sqrt(y_var_n) * y_scale,
        dy_mean_n * y_scale,
        np.sqrt(dy_var_n) * y_scale,
        ell,
    )


def compute_feenstra_ndos(v_grid: np.ndarray, i_grid: np.ndarray, didv_grid: np.ndarray) -> np.ndarray:
    """Compute broadened Feenstra normalized differential conductance (dI/dV) / sqrt((I/V)^2 + c^2)."""
    safe_v = np.where(np.abs(v_grid) < 0.03, np.sign(v_grid + 1e-9) * 0.03, v_grid)
    i_over_v = i_grid / safe_v
    active = np.abs(i_over_v[np.abs(v_grid) >= 0.4])
    c_broad = float(np.percentile(active, 25)) if active.size > 0 else 1e-12
    c_broad = max(c_broad, float(np.max(np.abs(didv_grid))) * 0.05, 1e-15)
    return didv_grid / np.sqrt(i_over_v ** 2 + c_broad ** 2)


def extract_defect_spectrum(
    cube: DatasetCube,
    defect: DetectedDefect,
    grid_points: int = 201,
) -> DefectSpectrum:
    """Extract uncertainty-quantified I-V, GP dI/dV, and Feenstra LDOS for a single defect."""
    unique_biases = np.sort(np.unique(np.round(cube.biases_v, 3)))
    track_df = defect.tracking_table

    i_def_m, i_def_s = [], []
    i_bg_m, i_bg_s = [], []
    i_exc_m, i_exc_s = [], []
    sat_fracs = []
    agg_flags = []

    for b in unique_biases:
        idxs = np.where(np.abs(cube.biases_v - b) < 1e-3)[0]
        def_samples = []
        bg_samples = []
        exc_samples = []
        sat_list = []

        for idx in idxs:
            for curr, sat_m in (
                (cube.current_trace[idx], cube.sat_mask_trace[idx]),
                (cube.current_retrace[idx], cube.sat_mask_retrace[idx]),
            ):
                sat_f = float(np.mean(sat_m[defect.mask]))
                sat_list.append(sat_f)
                valid_def = defect.mask & (~sat_m)
                valid_bg = defect.annulus_mask & (~sat_m)

                if np.any(valid_bg):
                    bg_val = float(np.median(curr[valid_bg]))
                else:
                    bg_val = float(np.median(curr[defect.annulus_mask]))

                if np.any(valid_def):
                    # Row-matched local background subtraction cancels fast-scan tip-resistance stripes!
                    ys, xs = np.nonzero(valid_def)
                    row_excess = []
                    for r in np.unique(ys):
                        row_bg_mask = valid_bg[r]
                        row_bg_val = float(np.median(curr[r, row_bg_mask])) if np.sum(row_bg_mask) >= 12 else bg_val
                        cols_r = xs[ys == r]
                        row_excess.append(curr[r, cols_r] - row_bg_val)
                    exc_val = float(np.mean(np.concatenate(row_excess)))
                    def_val = bg_val + exc_val
                else:
                    def_val = float(np.mean(curr[defect.mask]))
                    exc_val = def_val - bg_val

                def_samples.append(def_val)
                bg_samples.append(bg_val)
                exc_samples.append(exc_val)

        # Combine repeat + trace/retrace variance with spatially-averaged instrument noise floor
        def_arr = np.asarray(def_samples, dtype=np.float64)
        bg_arr = np.asarray(bg_samples, dtype=np.float64)
        exc_arr = np.asarray(exc_samples, dtype=np.float64)

        n_eff_def = max(1.0, float(np.sum(defect.mask)) * 0.25)
        n_eff_bg = max(1.0, float(np.sum(defect.annulus_mask)) * 0.25)
        spatial_floor_def = cube.noise_floor_a / np.sqrt(n_eff_def)
        spatial_floor_bg = cube.noise_floor_a / np.sqrt(n_eff_bg)

        sem_def = float(np.std(def_arr, ddof=1) / np.sqrt(max(1, def_arr.size))) if def_arr.size > 1 else spatial_floor_def
        sem_bg = float(np.std(bg_arr, ddof=1) / np.sqrt(max(1, bg_arr.size))) if bg_arr.size > 1 else spatial_floor_bg
        sem_exc = float(np.std(exc_arr, ddof=1) / np.sqrt(max(1, exc_arr.size))) if exc_arr.size > 1 else spatial_floor_def

        i_def_m.append(float(np.median(def_arr)))
        i_def_s.append(float(np.hypot(sem_def, spatial_floor_def)))
        i_bg_m.append(float(np.median(bg_arr)))
        i_bg_s.append(float(np.hypot(sem_bg, spatial_floor_bg)))
        i_exc_m.append(float(np.median(exc_arr)))
        i_exc_s.append(float(np.hypot(sem_exc, spatial_floor_def)))
        sat_fracs.append(float(np.mean(sat_list)))

        sub_flags = track_df.loc[np.abs(track_df["bias_v"] - b) < 1e-3, "reliability_flag"].tolist()
        if "SATURATED_CLIPPED" in sub_flags:
            agg_flags.append("SATURATED_CLIPPED")
        elif "UNRELIABLE_ARTIFACT" in sub_flags:
            agg_flags.append("UNRELIABLE_ARTIFACT")
        elif "RELIABLE" in sub_flags:
            agg_flags.append("RELIABLE")
        elif "WEAK_SIGNAL" in sub_flags:
            agg_flags.append("WEAK_SIGNAL")
        else:
            agg_flags.append("INDISTINGUISHABLE_BLIND")

    i_def_m = np.asarray(i_def_m)
    i_def_s = np.asarray(i_def_s)
    i_bg_m = np.asarray(i_bg_m)
    i_bg_s = np.asarray(i_bg_s)
    i_exc_m = np.asarray(i_exc_m)
    i_exc_s = np.asarray(i_exc_s)
    sat_fracs = np.asarray(sat_fracs)

    # Subtract DC zero-bias amplifier offset (e.g. ~-20 pA Asylum ORCA preamp offset at V=0)
    zero_idx = int(np.argmin(np.abs(unique_biases)))
    dc_offset_a = float(i_bg_m[zero_idx]) if abs(unique_biases[zero_idx]) <= 0.05 else 0.0
    i_def_m = i_def_m - dc_offset_a
    i_bg_m = i_bg_m - dc_offset_a

    # Fit heteroscedastic GP ONLY on unsaturated points, downweighting flagged artifacts
    unsat_mask = sat_fracs < 0.15
    if np.sum(unsat_mask) < 5:
        unsat_mask = sat_fracs < 0.50

    artifact_mult = np.array([4.0 if fl == "UNRELIABLE_ARTIFACT" else 1.0 for fl in agg_flags])
    bias_grid = np.linspace(float(unique_biases.min()), float(unique_biases.max()), grid_points)

    gp_i_def, gp_i_def_std, gp_g_def, gp_g_def_std, ell_def = fit_heteroscedastic_gp_with_derivative(
        unique_biases[unsat_mask],
        i_def_m[unsat_mask],
        (i_def_s * artifact_mult)[unsat_mask],
        bias_grid,
    )
    gp_i_bg, gp_i_bg_std, gp_g_bg, gp_g_bg_std, _ = fit_heteroscedastic_gp_with_derivative(
        unique_biases[unsat_mask],
        i_bg_m[unsat_mask],
        i_bg_s[unsat_mask],
        bias_grid,
    )
    gp_i_exc, gp_i_exc_std, gp_g_exc, gp_g_exc_std, _ = fit_heteroscedastic_gp_with_derivative(
        unique_biases[unsat_mask],
        i_exc_m[unsat_mask],
        (i_exc_s * artifact_mult)[unsat_mask],
        bias_grid,
    )

    # Mark regions on dense grid that lie within unsaturated experimental coverage
    valid_v_min = float(unique_biases[unsat_mask].min()) if np.any(unsat_mask) else float(unique_biases.min())
    valid_v_max = float(unique_biases[unsat_mask].max()) if np.any(unsat_mask) else float(unique_biases.max())
    valid_grid = (bias_grid >= valid_v_min) & (bias_grid <= valid_v_max)

    feenstra_def = compute_feenstra_ndos(bias_grid, gp_i_def, gp_g_def)
    feenstra_bg = compute_feenstra_ndos(bias_grid, gp_i_bg, gp_g_bg)

    # Baseline derivatives on raw biases (for Cycle 8 ablation)
    findiff = np.gradient(i_def_m, unique_biases)
    win_len = min(7, len(unique_biases) if len(unique_biases) % 2 == 1 else len(unique_biases) - 1)
    if win_len >= 5:
        dv = float(np.median(np.diff(unique_biases)))
        savgol = savgol_filter(i_def_m, window_length=win_len, polyorder=2, deriv=1, delta=dv)
    else:
        savgol = findiff.copy()

    return DefectSpectrum(
        defect_id=defect.defect_id,
        bias_grid_v=bias_grid,
        raw_biases_v=unique_biases,
        i_def_mean_a=i_def_m,
        i_def_std_a=i_def_s,
        i_bg_mean_a=i_bg_m,
        i_bg_std_a=i_bg_s,
        i_excess_mean_a=i_exc_m,
        i_excess_std_a=i_exc_s,
        sat_fraction=sat_fracs,
        reliability_flags=agg_flags,
        gp_i_def_a=gp_i_def,
        gp_i_def_std_a=gp_i_def_std,
        gp_didv_def_s=gp_g_def,
        gp_didv_def_std_s=gp_g_def_std,
        gp_i_bg_a=gp_i_bg,
        gp_i_bg_std_a=gp_i_bg_std,
        gp_didv_bg_s=gp_g_bg,
        gp_didv_bg_std_s=gp_g_bg_std,
        feenstra_def=feenstra_def,
        feenstra_bg=feenstra_bg,
        savgol_didv_def_s=savgol,
        findiff_didv_def_s=findiff,
        valid_grid_mask=valid_grid,
        gp_lengthscale_v=ell_def,
        gp_i_excess_a=gp_i_exc,
        gp_i_excess_std_a=gp_i_exc_std,
        gp_didv_excess_s=gp_g_exc,
        gp_didv_excess_std_s=gp_g_exc_std,
        dc_offset_a=dc_offset_a,
    )


def compute_sweep_hysteresis(spec_fwd: DefectSpectrum, spec_rev: DefectSpectrum) -> Dict[str, float]:
    """Quantify forward (+2->-2V) vs reverse (-2->+2V) hysteresis loop area and conductance shift."""
    v = spec_fwd.bias_grid_v
    i_rev_interp = np.interp(v, spec_rev.bias_grid_v, spec_rev.gp_i_def_a)
    g_rev_interp = np.interp(v, spec_rev.bias_grid_v, spec_rev.gp_didv_def_s)
    valid = spec_fwd.valid_grid_mask & (np.interp(v, spec_rev.bias_grid_v, spec_rev.valid_grid_mask.astype(float)) > 0.5)

    if np.sum(valid) < 5:
        return {"hysteresis_index": 0.0, "hysteresis_area_nA_V": 0.0, "didv_corr": 1.0}

    diff_i = np.abs(spec_fwd.gp_i_def_a[valid] - i_rev_interp[valid])
    norm_i = np.abs(spec_fwd.gp_i_def_a[valid]) + np.abs(i_rev_interp[valid]) + 1e-12
    area = float(np.trapezoid(diff_i, v[valid]))
    denom_area = float(np.trapezoid(0.5 * norm_i, v[valid])) + 1e-15
    hyst_idx = area / denom_area

    gf = spec_fwd.gp_didv_def_s[valid]
    gr = g_rev_interp[valid]
    corr = float(np.dot(gf, gr) / (np.linalg.norm(gf) * np.linalg.norm(gr) + 1e-18))

    return {
        "hysteresis_index": float(hyst_idx),
        "hysteresis_area_nA_V": float(area * 1e9),
        "didv_corr": float(corr),
    }

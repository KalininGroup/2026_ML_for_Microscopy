"""Feature extraction for the AFM image-quality score.

Every feature is computed on the plane-detrended trace/retrace pair
``(F_d, B_d)`` in nanometres.  The two directions are treated symmetrically
except where a quantity is explicitly a *difference* between them
(direction-specific noise, line-offset and spike diagnostics).

Feature families (all in physical units where applicable)
---------------------------------------------------------
Genuine reproducible detail (cross-direction coherent RMS, two scale bands):
    For each band-pass band ``k`` let ``a_k``, ``b_k`` be the band-passed
    forward and backward fields.  The coherent RMS
    ``coh_k = sqrt(max(mean((a_k-mean)(b_k-mean)), 0))`` is an unbiased
    estimator of the RMS amplitude of structure that is *shared* by the two
    scan directions, because independent direction-specific noise averages to
    zero in the cross-product.  Bands: ``mid`` = DoG(1, 4) px (captures the
    fine surface texture that noise competes with and that over-smoothing
    erases first) and ``coarse`` = DoG(4, 12) px (larger reproducible
    corrugation).  ``genuine_detail_nm = sqrt(coh_mid^2 + coh_coarse^2)`` is a
    combined amplitude; the sub-score combines the two bands geometrically
    with fixed weights (see ``scoring.py``).
Noise:
    Half-difference ``H = (F_d - B_d)/2`` after removing row/column medians;
    robust scale ``noise_sigma_nm = 1.4826 * MAD(H_hp)``.
Scan-line / directional artifacts:
    Excess row-median and column-median offsets of ``H`` beyond the sampling
    expectation ``sigma_n^2 / N`` of white noise, plus the fraction of pixels
    whose ``|H_hp|`` exceeds ``spike_threshold_sigma * sigma_n`` (spikes).
Trace-retrace consistency:
    Zero-mean normalised cross-correlation of the mid-band forward and
    backward fields, ``ncc_mid`` (plus ``ncc_coarse`` as a diagnostic).
Baselines (computed on the same arrays for comparison):
    ``Rq_T_nm`` (RMS roughness of the trace-retrace average), Laplacian
    variance and Brenner gradient of ``T``, and the roughness-to-noise ratio
    ``snr_Rq = Rq_T / noise_sigma``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, laplace

from .preprocessing import (
    bandpass,
    fill_nonfinite,
    mad_std,
    pearson_ncc,
    plane_detrend,
    robust_row_col_offsets,
    trim_margin,
)


@dataclass
class PreparedPair:
    """Container for the detrended pair and its intermediate fields."""

    F_d: np.ndarray
    B_d: np.ndarray
    T: np.ndarray
    H: np.ndarray
    margin: int
    n_nonfinite_replaced: int
    shape: tuple[int, int]


def prepare_pair(
    forward: np.ndarray,
    backward: np.ndarray,
    margin: int = 12,
) -> PreparedPair:
    """Validate, detrend and combine a forward/backward topography pair (nm)."""
    F = np.asarray(forward, dtype=np.float64)
    B = np.asarray(backward, dtype=np.float64)
    if F.ndim != 2 or B.ndim != 2:
        raise ValueError(f"expected 2-D arrays, got {F.shape} and {B.shape}")
    if F.shape != B.shape:
        raise ValueError(f"forward/backward shape mismatch: {F.shape} vs {B.shape}")
    if min(F.shape) <= 2 * margin + 8:
        raise ValueError(f"image {F.shape} too small for margin={margin} px")
    (F, B), n_bad, _ = fill_nonfinite([F, B])
    F_d = plane_detrend(F)
    B_d = plane_detrend(B)
    T = 0.5 * (F_d + B_d)
    H = 0.5 * (F_d - B_d)
    return PreparedPair(
        F_d=F_d, B_d=B_d, T=T, H=H, margin=margin,
        n_nonfinite_replaced=n_bad, shape=tuple(F.shape),
    )


def band_features(a: np.ndarray, b: np.ndarray, margin: int) -> dict[str, float]:
    """Coherent detail, NCC, RMS energies of one band-passed pair ``(a, b)``.

    Single-pass moments: with zero-mean ``am, bm`` and ``cov = mean(am*bm)``,
    ``var(T) = (va + vb + 2*cov)/4`` and ``var(H) = (va + vb - 2*cov)/4``.
    """
    a = trim_margin(a, margin)
    b = trim_margin(b, margin)
    am = a - a.mean()
    bm = b - b.mean()
    va = float(np.mean(am * am))
    vb = float(np.mean(bm * bm))
    cov = float(np.mean(am * bm))
    coh = float(np.sqrt(max(cov, 0.0)))
    denom = float(np.sqrt(max(va * vb, 0.0)))
    ncc = float(cov / denom) if denom > 1e-300 else 0.0
    var_t = max(0.25 * (va + vb + 2.0 * cov), 0.0)
    var_h = max(0.25 * (va + vb - 2.0 * cov), 0.0)
    return {
        "coh_nm": coh,
        "ncc": ncc,
        "rms_T_nm": float(np.sqrt(var_t)),
        "rms_H_nm": float(np.sqrt(var_h)),
        "rms_F_nm": float(np.sqrt(max(va, 0.0))),
        "rms_B_nm": float(np.sqrt(max(vb, 0.0))),
    }


def _gaussian_bands(z: np.ndarray, bands: dict[str, list[float]]) -> dict[str, np.ndarray]:
    """Band-pass fields of ``z`` sharing one Gaussian filter per unique sigma."""
    sigmas = sorted({float(s) for pair in bands.values() for s in pair})
    smooth = {s: (z if s == 0.0 else gaussian_filter(z, sigma=s, mode="reflect", truncate=4.0))
              for s in sigmas}
    return {name: smooth[float(pair[0])] - smooth[float(pair[1])]
            for name, pair in bands.items()}


def compute_features(prepared: PreparedPair, scoring_cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute all quality features for a prepared pair."""
    F_d, B_d, T, H = prepared.F_d, prepared.B_d, prepared.T, prepared.H
    m = int(scoring_cfg["trim_margin_px"])
    bands = scoring_cfg["bands_px"]

    # ---- multiscale reproducible detail + trace/retrace consistency -------------
    # Each unique Gaussian sigma is evaluated once per direction (mid and coarse
    # bands share the sigma=4 px low-pass).
    bands_F = _gaussian_bands(F_d, bands)
    bands_B = _gaussian_bands(B_d, bands)
    band_res: dict[str, dict[str, float]] = {}
    for name in ("mid", "coarse"):
        band_res[name] = band_features(bands_F[name], bands_B[name], m)
    coh_mid = band_res["mid"]["coh_nm"]
    coh_coarse = band_res["coarse"]["coh_nm"]
    genuine_detail = float(np.sqrt(coh_mid ** 2 + coh_coarse ** 2))

    # ---- noise sigma from half-difference after row/col median removal ---------
    row_med_full = np.median(H, axis=1)
    col_med_full = np.median(H, axis=0)
    g_med = float(np.median(H))
    H_hp = H - row_med_full[:, None] - col_med_full[None, :] + g_med
    H_hp_t = trim_margin(H_hp, m)
    noise_sigma = mad_std(H_hp_t)
    noise_sigma = float(max(noise_sigma, 1e-12))

    # ---- direction-specific scan-line (row) and fast-axis (col) offsets --------
    n_rows, n_cols = H.shape
    row_total = mad_std(row_med_full - g_med)
    col_total = mad_std(col_med_full - g_med)
    row_excess = float(np.sqrt(max(row_total ** 2 - noise_sigma ** 2 / n_cols, 0.0)))
    col_excess = float(np.sqrt(max(col_total ** 2 - noise_sigma ** 2 / n_rows, 0.0)))

    # ---- sparse direction-specific spikes --------------------------------------
    k_sig = float(scoring_cfg["spike_threshold_sigma"])
    n_trim = H_hp_t.size
    abs_hp = np.abs(H_hp_t)
    n_spike = int(np.count_nonzero(abs_hp > k_sig * noise_sigma))
    spike_fraction = float(n_spike / n_trim)
    max_abs_h_sigma = float(abs_hp.max() / noise_sigma)

    # ---- baselines on the trace-retrace average --------------------------------
    Tt = trim_margin(T, m)
    Rq_T = float(Tt.std())
    Rq_F = float(trim_margin(F_d, m).std())
    lapvar = float(np.var(laplace(Tt)))
    dt = Tt[:, 2:] - Tt[:, :-2]
    brenner = float(np.mean(dt * dt))
    snr_Rq = float(Rq_T / noise_sigma)

    # ---- diagnostics -----------------------------------------------------------
    ncc_full = pearson_ncc(trim_margin(F_d, m), trim_margin(B_d, m))
    Tt_rows = Tt.mean(axis=1)
    Tt_cols = Tt.mean(axis=0)

    return {
        # primary quality features
        "genuine_detail_nm": genuine_detail,
        "coh_mid_nm": coh_mid,
        "coh_coarse_nm": coh_coarse,
        "noise_sigma_nm": noise_sigma,
        "row_offset_excess_nm": row_excess,
        "col_offset_excess_nm": col_excess,
        "spike_fraction": spike_fraction,
        "ncc_mid": float(band_res["mid"]["ncc"]),
        "ncc_coarse": float(band_res["coarse"]["ncc"]),
        # supplementary diagnostics
        "ncc_full_detrended": ncc_full,
        "rms_T_mid_nm": band_res["mid"]["rms_T_nm"],
        "rms_H_mid_nm": band_res["mid"]["rms_H_nm"],
        "rms_T_coarse_nm": band_res["coarse"]["rms_T_nm"],
        "rms_H_coarse_nm": band_res["coarse"]["rms_H_nm"],
        "row_offset_total_nm": row_total,
        "col_offset_total_nm": col_total,
        "n_spike_pixels": n_spike,
        "n_trim_pixels": int(n_trim),
        "max_abs_h_sigma": max_abs_h_sigma,
        "row_mean_T_std_nm": float(Tt_rows.std()),
        "col_mean_T_std_nm": float(Tt_cols.std()),
        # baselines
        "Rq_T_nm": Rq_T,
        "Rq_F_nm": Rq_F,
        "lapvar_T_nm2": lapvar,
        "brenner_T_nm2": brenner,
        "snr_Rq": snr_Rq,
        # provenance
        "shape_rows": int(prepared.shape[0]),
        "shape_cols": int(prepared.shape[1]),
        "trim_margin_px": m,
        "n_nonfinite_replaced": int(prepared.n_nonfinite_replaced),
    }

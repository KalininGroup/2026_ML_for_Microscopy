"""Cycle 1B: Physics-aware AFM/cAFM preprocessing, saturation masking, and Trace↔Retrace alignment."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation

from . import ScanFrame


def masked_plane_and_line_level(
    img: np.ndarray,
    outlier_sigma: float = 2.5,
    n_iter: int = 2,
) -> np.ndarray:
    """Iterative masked 1st-order plane + scan-line median leveling.

    Masking bright/dark defects during line-leveling prevents horizontal "scar" artifacts
    that commonly distort defect heights in naive AFM flattening.
    """
    arr = np.asarray(img, dtype=np.float64).copy()
    arr = np.nan_to_num(arr, nan=np.nanmedian(arr))
    h, w = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    design = np.column_stack([np.ones(h * w), xx.ravel(), yy.ravel()])

    mask = np.ones((h, w), dtype=bool)
    out = arr.copy()

    for _ in range(n_iter):
        flat_mask = mask.ravel()
        if np.sum(flat_mask) < 16:
            flat_mask = np.ones(h * w, dtype=bool)
        coef, *_ = np.linalg.lstsq(design[flat_mask], arr.ravel()[flat_mask], rcond=None)
        plane = (design @ coef).reshape(h, w)
        out = arr - plane

        # Vectorized line-by-line median subtraction using unmasked pixels
        row_valid_cnt = np.sum(mask, axis=1)
        masked_rows = np.where(mask, out, np.nan)
        row_meds = np.where(
            row_valid_cnt >= 8,
            np.nanmedian(masked_rows, axis=1),
            np.median(out, axis=1),
        )
        out = out - row_meds[:, None]

        med = np.median(out)
        mad = 1.4826 * np.median(np.abs(out - med)) + 1e-18
        mask = np.abs(out - med) <= outlier_sigma * mad

    return out


def line_level_deflection(img: np.ndarray) -> np.ndarray:
    """Remove per-line median baseline drift from deflection error signal."""
    arr = np.asarray(img, dtype=np.float64).copy()
    arr = np.nan_to_num(arr, nan=np.nanmedian(arr))
    medians = np.median(arr, axis=1, keepdims=True)
    return arr - medians


def masked_row_destripe(
    img: np.ndarray,
    valid_mask: np.ndarray | None = None,
    outlier_sigma: float = 2.5,
    n_iter: int = 2,
) -> np.ndarray:
    """Iterative masked horizontal row-median subtraction for cAFM current destriping.

    Removes fast-scan line-to-line tip-contact-resistance stripes while masking localized
    defects on pass 2 so real circular defects do not induce dark horizontal scar troughs.
    """
    arr = np.asarray(img, dtype=np.float64).copy()
    h, w = arr.shape
    base_valid = np.ones((h, w), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    mask = base_valid.copy()
    out = arr.copy()

    import warnings
    base_cnt = np.sum(base_valid, axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        base_meds = np.where(
            base_cnt >= 8,
            np.nanmedian(np.where(base_valid, arr, np.nan), axis=1),
            np.median(arr, axis=1),
        )
        for _ in range(n_iter):
            row_cnt = np.sum(mask, axis=1)
            row_meds = np.where(
                row_cnt >= 16,
                np.nanmedian(np.where(mask, arr, np.nan), axis=1),
                base_meds,
            )
            out = arr - row_meds[:, None]
            vals = out[base_valid]
            if vals.size < 16:
                break
            med = float(np.median(vals))
            mad = 1.4826 * float(np.median(np.abs(vals - med))) + 1e-18
            mask = base_valid & (np.abs(out - med) <= outlier_sigma * mad)

    return out


def estimate_rail_and_noise(frames: List[ScanFrame], default_rail_a: float = 20e-9) -> Tuple[float, float, float]:
    """Automatically estimate amplifier saturation rail, 0V noise floor, and arcsinh scale."""
    all_max = [float(np.nanmax(np.abs(f.current_trace))) for f in frames]
    global_max = max(all_max) if all_max else default_rail_a

    # Check if values pile up near the maximum (signature of ADC/amplifier rail clipping)
    rail_a = default_rail_a
    if global_max > 1e-10:
        near_max_fracs = [float(np.mean(np.abs(f.current_trace) >= 0.995 * global_max)) for f in frames]
        if max(near_max_fracs) >= 0.005:
            rail_a = global_max

    # Estimate baseline noise from repeat-scan differences at low bias (|V| <= 0.4 V)
    low_diffs = []
    by_bias = {}
    for f in frames:
        by_bias.setdefault(round(f.bias_v, 3), []).append(f)
    for b, pair in by_bias.items():
        if abs(b) <= 0.5 and len(pair) >= 2:
            diff = pair[0].current_trace - pair[1].current_trace
            low_diffs.append(1.4826 * float(np.median(np.abs(diff - np.median(diff)))) / np.sqrt(2.0))

    if low_diffs:
        noise_floor_a = float(np.median(low_diffs))
    else:
        # Fallback: minimum spatial MAD across all frames
        mads = [1.4826 * float(np.median(np.abs(f.current_trace - np.median(f.current_trace)))) for f in frames]
        noise_floor_a = float(np.percentile(mads, 15))

    noise_floor_a = max(noise_floor_a, 1e-15)
    asinh_scale_a = max(3.0 * noise_floor_a, 1e-13)
    return rail_a, noise_floor_a, asinh_scale_a


def compress_current_asinh(current_a: np.ndarray, scale_a: float) -> np.ndarray:
    """Sign-preserving smooth dynamic range compression for pA-to-nA cAFM maps."""
    return np.arcsinh(np.asarray(current_a, dtype=np.float64) / max(scale_a, 1e-15))


def normalize_channel_for_reg(img: np.ndarray, mask: np.ndarray | None = None, hp_sigma: float = 12.0) -> np.ndarray:
    """High-pass filter and robustly standardize a 2D channel for registration."""
    arr = np.asarray(img, dtype=np.float64)
    if mask is not None and np.any(~mask):
        fill = float(np.median(arr[mask])) if np.any(mask) else 0.0
        arr = np.where(mask, arr, fill)
    bg = ndimage.gaussian_filter(arr, sigma=hp_sigma)
    hp = arr - bg
    med = np.median(hp)
    mad = 1.4826 * np.median(np.abs(hp - med)) + 1e-18
    normed = np.clip((hp - med) / mad, -6.0, 6.0)
    if mask is not None:
        normed = np.where(mask, normed, 0.0)
    return normed


def align_trace_retrace(
    frame: ScanFrame,
    asinh_scale_a: float,
    rail_current_a: float,
    max_shift_px: float = 16.0,
) -> ScanFrame:
    """Level channels, compute saturation masks, and subpixel-register Retrace onto Trace."""
    # 1. Level topography & deflection channels
    frame.height_trace = masked_plane_and_line_level(frame.height_trace)
    frame.height_retrace = masked_plane_and_line_level(frame.height_retrace)
    frame.zsensor_trace = masked_plane_and_line_level(frame.zsensor_trace)
    frame.zsensor_retrace = masked_plane_and_line_level(frame.zsensor_retrace)
    frame.deflection_trace = line_level_deflection(frame.deflection_trace)
    frame.deflection_retrace = line_level_deflection(frame.deflection_retrace)

    # 2. Saturation masks
    frame.sat_mask_trace = np.abs(frame.current_trace) >= 0.98 * rail_current_a
    frame.sat_mask_retrace = np.abs(frame.current_retrace) >= 0.98 * rail_current_a

    # 3. Estimate Trace↔Retrace shift primarily from ZSensor + unsaturated Current
    zt = normalize_channel_for_reg(frame.zsensor_trace)
    zr = normalize_channel_for_reg(frame.zsensor_retrace)
    dt = normalize_channel_for_reg(frame.deflection_trace)
    dr = normalize_channel_for_reg(frame.deflection_retrace)

    valid_ct = ~frame.sat_mask_trace
    valid_cr = ~frame.sat_mask_retrace
    sat_frac = 0.5 * (float(np.mean(frame.sat_mask_trace)) + float(np.mean(frame.sat_mask_retrace)))

    shifts = []
    weights = []

    # ZSensor shift (bias-invariant, no Z-piezo hysteresis)
    s_z, _, _ = phase_cross_correlation(zt, zr, upsample_factor=20, normalization="phase")
    if np.hypot(s_z[0], s_z[1]) <= max_shift_px:
        shifts.append(s_z)
        weights.append(0.55)

    # Deflection shift (strong fast-axis edges; sign flips in retrace for slope so use abs gradient)
    s_d, _, _ = phase_cross_correlation(np.abs(dt), np.abs(dr), upsample_factor=20, normalization="phase")
    if np.hypot(s_d[0], s_d[1]) <= max_shift_px:
        shifts.append(s_d)
        weights.append(0.20)

    # Current shift when unsaturated and non-flat
    if sat_frac < 0.35:
        ct_n = normalize_channel_for_reg(compress_current_asinh(frame.current_trace, asinh_scale_a), mask=valid_ct)
        cr_n = normalize_channel_for_reg(compress_current_asinh(frame.current_retrace, asinh_scale_a), mask=valid_cr)
        if np.std(ct_n) > 0.25 and np.std(cr_n) > 0.25:
            s_c, _, _ = phase_cross_correlation(ct_n, cr_n, upsample_factor=20, normalization="phase")
            if np.hypot(s_c[0], s_c[1]) <= max_shift_px:
                shifts.append(s_c)
                weights.append(0.35)

    if shifts:
        w_arr = np.asarray(weights)
        shift_vec = np.average(np.asarray(shifts), axis=0, weights=w_arr)
    else:
        shift_vec = np.array([0.0, 0.0])

    dy, dx = float(shift_vec[0]), float(shift_vec[1])
    frame.tr_shift_px = (dy, dx)

    # Warp retrace channels onto trace coordinate frame
    frame.height_retrace = ndimage.shift(frame.height_retrace, shift=(dy, dx), order=3, mode="nearest")
    frame.deflection_retrace = ndimage.shift(frame.deflection_retrace, shift=(dy, dx), order=3, mode="nearest")
    frame.zsensor_retrace = ndimage.shift(frame.zsensor_retrace, shift=(dy, dx), order=3, mode="nearest")
    frame.current_retrace = ndimage.shift(frame.current_retrace, shift=(dy, dx), order=1, mode="nearest")
    frame.sat_mask_retrace = ndimage.shift(
        frame.sat_mask_retrace.astype(np.float32), shift=(dy, dx), order=0, mode="nearest"
    ) > 0.5

    # Compute post-alignment Trace-Retrace correlation on ZSensor
    zt_post = normalize_channel_for_reg(frame.zsensor_trace)
    zr_post = normalize_channel_for_reg(frame.zsensor_retrace)
    crop = 8
    a = zt_post[crop:-crop, crop:-crop].ravel()
    b = zr_post[crop:-crop, crop:-crop].ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    frame.tr_corr = float(np.dot(a, b) / denom)
    return frame


def preprocess_all_frames(
    frames: List[ScanFrame],
    default_rail_a: float = 20e-9,
) -> Tuple[List[ScanFrame], float, float, float]:
    """Run Cycle 1B preprocessing across all frames in a dataset."""
    rail_a, noise_floor_a, asinh_scale_a = estimate_rail_and_noise(frames, default_rail_a=default_rail_a)
    processed = [align_trace_retrace(f, asinh_scale_a=asinh_scale_a, rail_current_a=rail_a) for f in frames]
    return processed, rail_a, noise_floor_a, asinh_scale_a

"""Cycle 2: Multi-channel drift estimation, global pose-graph optimization, and cube warping."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from skimage.registration import phase_cross_correlation

from . import DatasetCube, ScanFrame
from .io_ibw import build_qa_dataframe
from .preprocess import compress_current_asinh, masked_row_destripe, normalize_channel_for_reg


def _window2d(shape: Tuple[int, int]) -> np.ndarray:
    """2D Hann apodization window to suppress FFT border ringing."""
    h, w = shape
    wy = np.hanning(h)
    wx = np.hanning(w)
    return np.outer(wy, wx)


def _compute_psr(corr_surface: np.ndarray, peak_idx: Tuple[int, int], excl_radius: int = 5) -> float:
    """Compute Peak-to-Sidelobe Ratio (PSR) of a 2D correlation map as confidence metric."""
    h, w = corr_surface.shape
    py, px = peak_idx
    peak_val = float(corr_surface[py, px])
    yy, xx = np.ogrid[:h, :w]
    dy = np.minimum(np.abs(yy - py), h - np.abs(yy - py))
    dx = np.minimum(np.abs(xx - px), w - np.abs(xx - px))
    sidelobe = corr_surface[(dy > excl_radius) | (dx > excl_radius)]
    mu = float(np.mean(sidelobe))
    sd = float(np.std(sidelobe)) + 1e-12
    return max(0.0, (peak_val - mu) / sd)


def _parabolic_subpixel_peak(surf: np.ndarray, py: int, px: int) -> Tuple[float, float]:
    """3x3 quadratic/parabolic subpixel peak refinement on periodic 2D correlation surface (~0.03 px accuracy)."""
    h, w = surf.shape
    ym, yp = (py - 1) % h, (py + 1) % h
    xm, xp = (px - 1) % w, (px + 1) % w
    c0 = float(surf[py, px])
    denom_y = float(surf[ym, px]) - 2.0 * c0 + float(surf[yp, px])
    denom_x = float(surf[py, xm]) - 2.0 * c0 + float(surf[py, xp])
    dy_sub = 0.5 * (float(surf[ym, px]) - float(surf[yp, px])) / denom_y if abs(denom_y) > 1e-12 else 0.0
    dx_sub = 0.5 * (float(surf[py, xm]) - float(surf[py, xp])) / denom_x if abs(denom_x) > 1e-12 else 0.0
    return float(np.clip(dy_sub, -0.5, 0.5)), float(np.clip(dx_sub, -0.5, 0.5))


def _phase_corr_from_precomputed_rfft(
    ref_rffts: List[np.ndarray],
    mov_rffts: List[np.ndarray],
    weights: List[float],
    shape: Tuple[int, int],
    allowed_mask: np.ndarray,
    gy: np.ndarray,
    gx: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Ultra-fast multi-channel subpixel phase correlation using precomputed rfft2 & parabolic peak fit."""
    h, w = shape
    fused_corr = np.zeros((h, w), dtype=np.float64)
    w_sum = 0.0
    for f_ref, f_mov, wt in zip(ref_rffts, mov_rffts, weights):
        if wt <= 1e-6:
            continue
        cross = f_ref * np.conj(f_mov)
        phase_surf = np.fft.irfft2(cross / (np.abs(cross) + 1e-9), s=(h, w))
        fused_corr += wt * phase_surf
        w_sum += wt

    if w_sum <= 1e-6:
        return np.array([0.0, 0.0]), 0.0
    fused_corr /= w_sum

    masked_corr = np.where(allowed_mask, fused_corr, -np.inf)
    peak_flat = int(np.argmax(masked_corr))
    py, px = np.unravel_index(peak_flat, (h, w))
    psr = _compute_psr(fused_corr, (py, px))

    dy_sub, dx_sub = _parabolic_subpixel_peak(fused_corr, py, px)
    dy = float(gy[py, px]) + dy_sub
    dx = float(gx[py, px]) + dx_sub
    return np.array([dy, dx], dtype=np.float64), float(psr)


def multichannel_phase_corr(
    ref_channels: List[np.ndarray],
    mov_channels: List[np.ndarray],
    weights: List[float],
    upsample_factor: int = 20,
    max_shift_px: float = 40.0,
) -> Tuple[np.ndarray, float]:
    """Compute fused multi-channel subpixel shift (dy, dx) and PSR confidence."""
    h, w = ref_channels[0].shape
    win = _window2d((h, w))
    ref_rffts = [np.fft.rfft2(ch * win) for ch in ref_channels]
    mov_rffts = [np.fft.rfft2(ch * win) for ch in mov_channels]
    fy = np.fft.fftfreq(h) * h
    fx = np.fft.fftfreq(w) * w
    gy, gx = np.meshgrid(fy, fx, indexing="ij")
    allowed = np.hypot(gy, gx) <= max_shift_px
    return _phase_corr_from_precomputed_rfft(ref_rffts, mov_rffts, weights, (h, w), allowed, gy, gx)


def _extract_reg_features(frame: ScanFrame, asinh_scale_a: float) -> Tuple[List[np.ndarray], float]:
    """Build 3-channel registration stack [ZSensor, Deflection, asinh(Current)] and current SNR weight."""
    z_avg = 0.5 * (frame.zsensor_trace + frame.zsensor_retrace)
    d_avg = 0.5 * (np.abs(frame.deflection_trace) + np.abs(frame.deflection_retrace))
    c_avg = 0.5 * (frame.current_trace + frame.current_retrace)
    valid_c = ~(frame.sat_mask_trace | frame.sat_mask_retrace)

    fz = normalize_channel_for_reg(z_avg)
    fd = normalize_channel_for_reg(d_avg)
    c_comp = compress_current_asinh(c_avg, asinh_scale_a)
    c_destriped = masked_row_destripe(c_comp, valid_mask=valid_c)
    fc = normalize_channel_for_reg(c_destriped, mask=valid_c)

    # Adaptive current quality weight: drops to 0 when saturated or flat inside bandgap
    sat_frac = 1.0 - float(np.mean(valid_c))
    c_activity = float(np.percentile(np.abs(c_comp[valid_c]), 98)) if np.any(valid_c) else 0.0
    snr_factor = float(np.clip((c_activity - 1.5) / 3.0, 0.0, 1.0))
    sat_factor = float(np.clip(1.0 - sat_frac / 0.4, 0.0, 1.0))
    w_curr = 0.45 * snr_factor * sat_factor

    return [fz, fd, fc], w_curr


def solve_pose_graph_1d(
    n_nodes: int,
    edges: List[Tuple[int, int, float, float]],
    smooth_lambda: float = 0.8,
    vel_lambda: float = 0.05,
    huber_delta: float = 1.5,
    n_irls: int = 8,
) -> np.ndarray:
    """Solve 1D global pose-graph with Huber IRLS robustification + thermal smoothness & blind-span damping.

    Edge tuple: (i, j, u_ij, weight) where u_ij ≈ p[j] - p[i] (shift aligning frame j onto frame i).
    """
    if n_nodes <= 1:
        return np.zeros(n_nodes, dtype=np.float64)

    # 2nd-difference smoothness (thermal drift continuity)
    rows_s, cols_s, vals_s = [], [], []
    for t in range(1, n_nodes - 1):
        r = t - 1
        rows_s.extend([r, r, r])
        cols_s.extend([t - 1, t, t + 1])
        vals_s.extend([1.0, -2.0, 1.0])
    D2 = sparse.csr_matrix((vals_s, (rows_s, cols_s)), shape=(max(0, n_nodes - 2), n_nodes))
    S_mat = smooth_lambda * (D2.T @ D2)

    # Gentle 1st-difference velocity damping prevents wild linear extrapolation across long blind-bias spans
    rows_v, cols_v, vals_v = [], [], []
    for t in range(n_nodes - 1):
        rows_v.extend([t, t])
        cols_v.extend([t, t + 1])
        vals_v.extend([-1.0, 1.0])
    D1 = sparse.csr_matrix((vals_v, (rows_v, cols_v)), shape=(max(0, n_nodes - 1), n_nodes))
    S_mat = S_mat + vel_lambda * (D1.T @ D1)

    p = np.zeros(n_nodes, dtype=np.float64)
    robust_w = np.ones(len(edges), dtype=np.float64)

    # Anchor weight on node 0
    anchor = sparse.lil_matrix((n_nodes, n_nodes), dtype=np.float64)
    anchor[0, 0] = 1e6
    anchor = anchor.tocsr()

    for _ in range(n_irls):
        rows_a, cols_a, vals_a = [], [], []
        rhs = np.zeros(n_nodes, dtype=np.float64)
        for idx, (i, j, u_ij, base_w) in enumerate(edges):
            w_eff = max(base_w * robust_w[idx], 1e-6)
            # Contribution of w_eff * (p[j] - p[i] - u_ij)^2
            rows_a.extend([i, i, j, j])
            cols_a.extend([i, j, i, j])
            vals_a.extend([w_eff, -w_eff, -w_eff, w_eff])
            rhs[i] -= w_eff * u_ij
            rhs[j] += w_eff * u_ij

        A = sparse.csr_matrix((vals_a, (rows_a, cols_a)), shape=(n_nodes, n_nodes)) + S_mat + anchor
        p = spsolve(A, rhs)

        # Update Huber weights
        for idx, (i, j, u_ij, _) in enumerate(edges):
            resid = abs((p[j] - p[i]) - u_ij)
            robust_w[idx] = 1.0 if resid <= huber_delta else (huber_delta / resid)

    # Pin drift so median frame has near-zero shift (maximizes overlapping FOV!)
    p = p - np.median(p)
    return p


def estimate_drift_multichannel_posegraph(
    frames: List[ScanFrame],
    asinh_scale_a: float,
    offsets: Tuple[int, ...] = (1, 2, 3, 5),
    anchor_stride: int = 10,
    smooth_lambda: float = 0.6,
    max_shift_px: float = 40.0,
) -> Tuple[np.ndarray, Dict]:
    """Cycle 2 core: Self-adaptive multi-channel phase-correlation + PSR-weighted global pose-graph.

    Automatically measures topographic informativeness (Trace↔Retrace ZSensor correlation):
    - On rough/stepped surfaces (rho_TR > 0.25), ZSensor + Deflection anchor bias-invariant drift.
    - On atomically flat 2D crystals (e.g. exfoliated MoS2, rho_TR < 0.15), noisy topography is
      auto-downweighted so destriped asinh(Current) drives active-bias alignment while thermal
      smoothness regularization bridges blind/bandgap voltages without jitter.
    """
    n = len(frames)
    h, w = frames[0].current_trace.shape
    win = _window2d((h, w))
    fy = np.fft.fftfreq(h) * h
    fx = np.fft.fftfreq(w) * w
    gy, gx = np.meshgrid(fy, fx, indexing="ij")
    allowed = np.hypot(gy, gx) <= max_shift_px

    # Precompute windowed rfft2 ONCE per frame (eliminates ~2,000 redundant 2D FFTs per dataset!)
    rfft_feats = []
    curr_weights = []
    for f in frames:
        ch_list, wc = _extract_reg_features(f, asinh_scale_a)
        rfft_feats.append([np.fft.rfft2(ch * win) for ch in ch_list])
        curr_weights.append(wc)

    med_tr_corr = float(np.median([f.tr_corr for f in frames])) if frames else 0.0
    topo_info = float(np.clip((med_tr_corr - 0.12) / 0.35, 0.0, 1.0))

    # Adaptive channel weights & thermal smoothness prior
    w_z_base = 0.06 + 0.54 * topo_info
    w_d_base = 0.03 + 0.22 * topo_info
    eff_smooth = smooth_lambda + 4.5 * (1.0 - topo_info)

    edges_y: List[Tuple[int, int, float, float]] = []
    edges_x: List[Tuple[int, int, float, float]] = []
    psr_list = []

    pair_set = set()
    for i in range(n):
        for off in offsets:
            j = i + off
            if j < n:
                pair_set.add((i, j, False))
    # Long-range topographic anchor links only when topography carries real signal
    if topo_info >= 0.25:
        for i in range(0, n, anchor_stride):
            for j in range(i + anchor_stride, min(n, i + 3 * anchor_stride + 1), anchor_stride):
                pair_set.add((i, j, True))

    for i, j, topo_only in sorted(pair_set):
        wc_pair = 0.0 if topo_only else min(curr_weights[i], curr_weights[j])
        # Boost current weight on atomically flat surfaces when both frames have active contrast
        wc_eff = wc_pair * (1.0 + 1.4 * (1.0 - topo_info))
        weights = [w_z_base, w_d_base, wc_eff]
        shift_ij, psr = _phase_corr_from_precomputed_rfft(
            rfft_feats[i],
            rfft_feats[j],
            weights=weights,
            shape=(h, w),
            allowed_mask=allowed,
            gy=gy,
            gx=gx,
        )
        # On flat surfaces, heavily downweight blind-bias pairs where current has no contrast!
        signal_trust = max(topo_info, min(1.0, wc_pair / 0.18))
        gap = j - i
        edge_w = signal_trust * (max(psr - 2.0, 0.15) ** 2) / (1.0 + 0.15 * (gap - 1))
        edges_y.append((i, j, float(shift_ij[0]), float(edge_w)))
        edges_x.append((i, j, float(shift_ij[1]), float(edge_w)))
        psr_list.append(psr)

    # Gentle velocity damping when flat surface has long blind stretches (prevents 10 nm runaways)
    vel_damp = 0.02 + 0.45 * (1.0 - topo_info)
    py = solve_pose_graph_1d(n, edges_y, smooth_lambda=eff_smooth, vel_lambda=vel_damp)
    px = solve_pose_graph_1d(n, edges_x, smooth_lambda=eff_smooth, vel_lambda=vel_damp)
    shifts_px = np.column_stack([py, px])

    diagnostics = {
        "n_edges": len(edges_y),
        "median_psr": float(np.median(psr_list)) if psr_list else 0.0,
        "min_psr": float(np.min(psr_list)) if psr_list else 0.0,
        "mean_curr_weight": float(np.mean(curr_weights)),
        "topo_informativeness": round(topo_info, 3),
        "effective_smooth_lambda": round(eff_smooth, 2),
        "max_drift_px": float(np.max(np.hypot(py - py[0], px - px[0]))),
    }
    return shifts_px, diagnostics


def estimate_drift_current_only(
    frames: List[ScanFrame],
    asinh_scale_a: float,
    max_shift_px: float = 40.0,
) -> np.ndarray:
    """Naive sequential Current-only drift baseline (used in Cycle 8 ablation)."""
    n = len(frames)
    shifts = np.zeros((n, 2), dtype=np.float64)
    prev_c = None
    for i, f in enumerate(frames):
        valid = ~(f.sat_mask_trace | f.sat_mask_retrace)
        c_avg = 0.5 * (f.current_trace + f.current_retrace)
        fc = normalize_channel_for_reg(compress_current_asinh(c_avg, asinh_scale_a), mask=valid)
        if prev_c is not None:
            s_ij, _ = multichannel_phase_corr([prev_c], [fc], [1.0], upsample_factor=10, max_shift_px=max_shift_px)
            shifts[i] = shifts[i - 1] + s_ij
        prev_c = fc
    shifts -= np.median(shifts, axis=0, keepdims=True)
    return shifts


def build_aligned_cube(
    frames: List[ScanFrame],
    shifts_px: np.ndarray,
    name: str,
    material: str,
    sweep_direction: str,
    asinh_scale_a: float,
    rail_current_a: float,
    noise_floor_a: float,
) -> DatasetCube:
    """Warp all 8 channels of every scan using estimated drift trajectory into a 4D DatasetCube."""
    n = len(frames)
    h, w = frames[0].current_trace.shape

    ht = np.empty((n, h, w), dtype=np.float64)
    hr = np.empty((n, h, w), dtype=np.float64)
    dt = np.empty((n, h, w), dtype=np.float64)
    dr = np.empty((n, h, w), dtype=np.float64)
    zt = np.empty((n, h, w), dtype=np.float64)
    zr = np.empty((n, h, w), dtype=np.float64)
    ct = np.empty((n, h, w), dtype=np.float64)
    cr = np.empty((n, h, w), dtype=np.float64)
    st = np.empty((n, h, w), dtype=bool)
    sr = np.empty((n, h, w), dtype=bool)

    valid_counts = np.zeros((h, w), dtype=np.int32)

    for i, f in enumerate(frames):
        dy, dx = float(shifts_px[i, 0]), float(shifts_px[i, 1])
        ht[i] = ndimage.shift(f.height_trace, (dy, dx), order=3, mode="nearest")
        hr[i] = ndimage.shift(f.height_retrace, (dy, dx), order=3, mode="nearest")
        dt[i] = ndimage.shift(f.deflection_trace, (dy, dx), order=3, mode="nearest")
        dr[i] = ndimage.shift(f.deflection_retrace, (dy, dx), order=3, mode="nearest")
        zt[i] = ndimage.shift(f.zsensor_trace, (dy, dx), order=3, mode="nearest")
        zr[i] = ndimage.shift(f.zsensor_retrace, (dy, dx), order=3, mode="nearest")
        # Order=1 for current prevents Gibbs ringing near sharp ±20 nA saturation cliffs
        ct[i] = ndimage.shift(f.current_trace, (dy, dx), order=1, mode="nearest")
        cr[i] = ndimage.shift(f.current_retrace, (dy, dx), order=1, mode="nearest")
        st[i] = ndimage.shift(f.sat_mask_trace.astype(np.float32), (dy, dx), order=0, mode="constant", cval=0.0) > 0.5
        sr[i] = ndimage.shift(f.sat_mask_retrace.astype(np.float32), (dy, dx), order=0, mode="constant", cval=0.0) > 0.5

        # Accumulate per-pixel FOV visibility across scans (robust to large drift on 10 nm scans)
        y_lo = max(0, int(np.ceil(dy)))
        y_hi = min(h, int(np.floor(h + dy)))
        x_lo = max(0, int(np.ceil(dx)))
        x_hi = min(w, int(np.floor(w + dx)))
        if y_hi > y_lo and x_hi > x_lo:
            valid_counts[y_lo:y_hi, x_lo:x_hi] += 1

    # Require pixels to be inside FOV for at least 65% of scans (falls back to 50% if extreme drift)
    valid_fov = valid_counts >= int(np.ceil(0.65 * n))
    if np.mean(valid_fov) < 0.35:
        valid_fov = valid_counts >= int(np.ceil(0.50 * n))

    qa_df = build_qa_dataframe(frames, rail_current_a=rail_current_a)

    return DatasetCube(
        name=name,
        material=material,
        sweep_direction=sweep_direction,
        scan_size_nm=frames[0].scan_size_nm,
        pixel_size_nm=frames[0].pixel_size_nm,
        biases_v=np.array([f.bias_v for f in frames], dtype=np.float64),
        repeat_ids=np.array([f.repeat_id for f in frames], dtype=int),
        file_names=[f.file_name for f in frames],
        height_trace=ht,
        height_retrace=hr,
        deflection_trace=dt,
        deflection_retrace=dr,
        zsensor_trace=zt,
        zsensor_retrace=zr,
        current_trace=ct,
        current_retrace=cr,
        sat_mask_trace=st,
        sat_mask_retrace=sr,
        valid_fov_mask=valid_fov,
        drift_px=shifts_px,
        tr_shifts_px=np.array([f.tr_shift_px for f in frames], dtype=np.float64),
        tr_corrs=np.array([f.tr_corr for f in frames], dtype=np.float64),
        asinh_scale_a=asinh_scale_a,
        rail_current_a=rail_current_a,
        noise_floor_a=noise_floor_a,
        qa_records=qa_df.to_dict(orient="records"),
    )


def align_sweep_pair(
    cube_ref: DatasetCube,
    cube_mov: DatasetCube,
    salience_ref: np.ndarray | None = None,
    salience_mov: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """Compute global translation (dy, dx) mapping cube_mov onto cube_ref (e.g. DS2 -> DS1).

    Fuses ZSensor topography AND multi-bias electronic salience maps so cross-sweep
    registration stays locked even on atomically flat 2D crystals like exfoliated MoS2!
    """
    med_tr = float(np.median(np.concatenate([cube_ref.tr_corrs, cube_mov.tr_corrs])))
    topo_info = float(np.clip((med_tr - 0.12) / 0.35, 0.0, 1.0))

    z_ref = normalize_channel_for_reg(np.median(0.5 * (cube_ref.zsensor_trace + cube_ref.zsensor_retrace), axis=0))
    z_mov = normalize_channel_for_reg(np.median(0.5 * (cube_mov.zsensor_trace + cube_mov.zsensor_retrace), axis=0))

    refs = [z_ref]
    movs = [z_mov]
    weights = [0.20 + 0.60 * topo_info]

    if salience_ref is not None and salience_mov is not None:
        s_ref = normalize_channel_for_reg(salience_ref, hp_sigma=32.0)
        s_mov = normalize_channel_for_reg(salience_mov, hp_sigma=32.0)
        refs.append(s_ref)
        movs.append(s_mov)
        weights.append(0.85 * (1.0 - 0.5 * topo_info))

    shift_px, psr = multichannel_phase_corr(refs, movs, weights, upsample_factor=20, max_shift_px=96.0)
    return shift_px, psr

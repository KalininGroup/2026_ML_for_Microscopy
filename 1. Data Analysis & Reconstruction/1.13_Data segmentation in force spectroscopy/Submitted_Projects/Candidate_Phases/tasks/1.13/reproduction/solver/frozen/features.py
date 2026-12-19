"""Feature extraction, artifact handling (bad curves, slope, drift),
edge-preserving joint bilateral smoothing, and 2D pass alignment for AFM force-curve maps.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d, gaussian_filter, binary_dilation
from sklearn.decomposition import PCA


CORE_FEATURE_NAMES = [
    "adhesion",
    "stiffness",
    "modulus_proxy",
    "adh_work",
    "dissipation",
    "ringing",
    "pca_1",
    "pca_2",
    "pca_3",
    "pca_4",
]


def _fit_line(x, y):
    """Vectorized OLS slope b and intercept a for y ~ b*x + a along axis 1."""
    xm = x.mean(axis=1, keepdims=True)
    ym = y.mean(axis=1, keepdims=True)
    dx = x - xm
    denom = (dx * dx).sum(axis=1)
    b = np.where(denom > 1e-12, (dx * (y - ym)).sum(axis=1) / np.where(denom > 1e-12, denom, 1.0), 0.0)
    a = ym[:, 0] - b * xm[:, 0]
    return b, a


def _robust_mad(x):
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    return med, max(mad, 1e-9)


def _baseline_correct(F, d, kind, meta):
    """Per-curve baseline offset + linear tilt removal.
    Returns G (baseline-corrected force, nN), baseline_std (nN), far_mask (bool of len n).
    """
    M, N = F.shape
    far = np.zeros(N, dtype=bool)
    if kind == "wavemode":
        nb = max(10, N // 4)
        far[:nb] = True
        F_clean = np.nan_to_num(F, nan=0.0)
        d_clean = np.nan_to_num(d, nan=0.0)
        b, a = _fit_line(d_clean[:, :nb], F_clean[:, :nb])
        G = F_clean - (b[:, None] * d_clean + a[:, None])
        G = G - G[:, :nb].mean(axis=1, keepdims=True)
        b_std = G[:, :nb].std(axis=1)
    elif kind == "peakforce":
        # t=199..249 is far from surface in Bruker 255-pt PeakForce curves
        i0, i1 = min(199, N - 30), min(249, N)
        far[i0:i1] = True
        F_clean = np.nan_to_num(F, nan=0.0)
        t_idx = np.broadcast_to(np.arange(N, dtype=np.float64)[None, :], (M, N))
        b, a = _fit_line(t_idx[:, i0:i1], F_clean[:, i0:i1])
        # Only subtract baseline offset (tilt over full sine period can extrapolate poorly; offset is exact)
        G = F_clean - F_clean[:, i0:i1].mean(axis=1, keepdims=True)
        # Estimate noise after detrending the far window itself
        G_far_detr = F_clean[:, i0:i1] - (b[:, None] * t_idx[:, i0:i1] + a[:, None])
        b_std = G_far_detr.std(axis=1)
    elif kind == "forcevolume":
        na = int(meta.get("na", N // 2))
        nr = N - na
        nb = max(10, nr // 5)
        far[N - nb:] = True
        R_far = F[:, N - nb:]
        # Fit baseline offset & gentle linear tilt on retract far segment
        d_far = d[:, N - nb:]
        R_far_c = np.nan_to_num(R_far, nan=0.0)
        d_far_c = np.nan_to_num(d_far, nan=0.0)
        b, a = _fit_line(d_far_c, R_far_c)
        # Guard against noisy tilt extrapolation when far segment is short
        if nr < 80:
            b = np.zeros_like(b)
        base_lvl = np.nanmean(R_far, axis=1)
        d_ref = np.nanmean(d_far, axis=1)
        G = F - (base_lvl[:, None] + b[:, None] * (d - d_ref[:, None]))
        b_std = np.nanstd(G[:, N - nb:], axis=1)
    else:
        raise ValueError(f"Unknown curve kind: {kind}")
    return G, b_std, far


def _detect_bad_curves(F_raw, G, b_std, kind, meta, ny, nx):
    """Separate (1) contiguous off-sample / non-contact regions from
    (2) isolated bad/corrupted curves, without discarding genuine minority islands.
    Returns bad_mask (ny, nx) bool, non_contact_mask (ny, nx) bool.
    """
    from scipy.ndimage import uniform_filter, label as cc_label
    M, N = F_raw.shape
    bad = np.zeros(M, dtype=bool)

    # 1. Missing samples: any NaN in retract (or >40% NaN in approach)
    if kind == "forcevolume":
        na = int(meta.get("na", N // 2))
        bad |= np.isnan(F_raw[:, na:]).any(axis=1)
        bad |= (np.isnan(F_raw[:, :na]).mean(axis=1) > 0.40)
    else:
        bad |= ~np.isfinite(F_raw).all(axis=1)

    G0 = np.nan_to_num(G, nan=0.0)
    ptp = np.ptp(G0, axis=1)
    ptp_med, _ = _robust_mad(ptp[~bad] if (~bad).any() else ptp)

    # 2. Flatline / non-contact curves: very low curve range (<10% of median range)
    flat_2d = (ptp < 0.10 * max(ptp_med, 1e-6)).reshape(ny, nx)
    # Split flat pixels into contiguous off-sample zones (>= 25 px) vs isolated bad curves
    non_contact_2d = np.zeros((ny, nx), dtype=bool)
    if flat_2d.any():
        comp, n_comp = cc_label(flat_2d)
        for cid in range(1, n_comp + 1):
            m = (comp == cid)
            if m.sum() >= 25:
                non_contact_2d |= m
            else:
                bad |= m.ravel()

    # 3. Extreme baseline noise or single-sample jump glitches (only if spatially isolated!)
    ok_ref = (~bad) & (~non_contact_2d.ravel())
    b_med, b_mad = _robust_mad(b_std[ok_ref] if ok_ref.any() else b_std)
    spike_diff = np.max(np.abs(np.diff(G0, axis=1)), axis=1)
    s_med, s_mad = _robust_mad(spike_diff[ok_ref] if ok_ref.any() else spike_diff)

    cand_glitch = (b_std > b_med + 9.0 * b_mad) | (spike_diff > s_med + 10.0 * s_mad)
    cand_2d = cand_glitch.reshape(ny, nx) & (~non_contact_2d)
    neigh_cnt = uniform_filter(cand_2d.astype(np.float64), size=3, mode="nearest") * 9.0 - cand_2d
    isolated_glitch = cand_2d & (neigh_cnt < 2.5)
    bad |= isolated_glitch.ravel()

    bad_2d = bad.reshape(ny, nx) & (~non_contact_2d)
    return bad_2d, non_contact_2d


def extract_pass_features(F, d, topo, kind, meta, pca_model=None):
    """Extract physical + PCA + ringing features for a single pass (ny, nx, n).
    Returns a dict with:
      X_raw: (ny, nx, D) float64 features (bad curves replaced by local neighbor median)
      X_slope_corr: (ny, nx, D) float64 features with global |∇topo| dependence removed
      feature_names: list[str]
      peak_map: (ny, nx) float64 peak force (diagnostic / baseline)
      bad_mask: (ny, nx) bool
      slope_mag: (ny, nx) float64 or None
      diagnostics: dict (bad_frac, slope_r2, row_r2, curve_range_med, baseline_noise_med)
      pca_model: fitted PCA object (for optional reuse)
    """
    ny, nx, N = F.shape
    M = ny * nx
    F2 = F.reshape(M, N)
    d2 = d.reshape(M, N)

    G, b_std, far_mask = _baseline_correct(F2, d2, kind, meta)
    bad_2d, non_contact_2d = _detect_bad_curves(F2, G, b_std, kind, meta, ny, nx)
    bad = bad_2d.ravel()
    non_contact = non_contact_2d.ravel()
    valid = (~bad) & (~non_contact)
    if valid.sum() < max(20, int(0.1 * M)):
        valid = np.isfinite(np.nan_to_num(G, nan=0.0)).all(axis=1)

    G0 = np.nan_to_num(G, nan=0.0)
    d0 = np.nan_to_num(d2, nan=0.0)
    X_idx = np.arange(N)

    # --- Physical features per curve geometry ---
    if kind == "wavemode":
        # Retract is roughly samples N//2 .. N-1 (peak near 74, adhesion min near 92..110)
        h0 = N // 2
        H = G0[:, h0:N - 1]
        peak = H.max(axis=1)
        ip = h0 + H.argmax(axis=1)
        adh = -H.min(axis=1)
        ia = h0 + H.argmin(axis=1)

        # Contact slope & DMT modulus proxy over retract contact (peak -> zero crossing)
        after_p = X_idx[None, :] >= ip[:, None]
        neg = G0 < 0.0
        has_neg = (neg & after_p).any(axis=1)
        i0 = np.where(has_neg, (neg & after_p).argmax(axis=1), np.minimum(ip + 12, N - 1))
        back = (~neg) & (X_idx[None, :] > ia[:, None])
        i1 = np.where(back.any(axis=1), back.argmax(axis=1), N - 1)

        # Adhesion work: integral of -G over negative retract well wrt d
        well = (X_idx[None, :] >= i0[:, None]) & (X_idx[None, :] <= i1[:, None])
        P = np.clip(-G0, 0.0, None) * well
        dd = np.diff(d0, axis=1)
        adh_work = np.abs(((P[:, 1:] + P[:, :-1]) * 0.5 * dd).sum(axis=1))

        # Hysteresis dissipation: full closed-loop area |integral F dd|
        dissipation = np.abs(np.trapezoid(G0, d0, axis=1))

        # Stiffness: robust linear slope |dF/dd| on upper retract contact (ip+1 .. min(i0, ip+12))
        # Using free drive proxy d_drive = d - G/k for conditioning (matches c/measure.py)
        k_sp = float(meta.get("k_N_m", 4.0))
        d_drive = d0 - G0 / max(k_sp, 1e-6)
        stiff = np.zeros(M, dtype=np.float64)
        mod_proxy = np.zeros(M, dtype=np.float64)
        for i in range(M):
            s0 = min(int(ip[i]) + 2, N - 6)
            s1 = min(max(int(i0[i]), s0 + 5), min(s0 + 14, N - 1))
            xd = d_drive[i, s0:s1]
            xg = d0[i, s0:s1]
            yg = G0[i, s0:s1]
            if len(xd) >= 3 and np.ptp(xd) > 1e-6:
                vx = xd - xd.mean()
                stiff[i] = abs(np.dot(vx, yg - yg.mean()) / (np.dot(vx, vx) + 1e-12))
            # DMT proxy: (-d((G + adh)^(2/3))/dd)^1.5
            if len(xg) >= 3 and np.ptp(xg) > 1e-6:
                y23 = np.clip(yg + max(adh[i], 0.0), 0.0, None) ** (2.0 / 3.0)
                vx = xg - xg.mean()
                sl = np.dot(vx, y23 - y23.mean()) / (np.dot(vx, vx) + 1e-12)
                mod_proxy[i] = (abs(sl) ** 1.5)

        # Ringing: high-frequency residual RMS in far baseline + post-pull-off segment
        smooth_G = uniform_filter1d(G0, size=7, axis=1, mode="nearest")
        hf = G0 - smooth_G
        ring_mask = far_mask.copy()
        ring_mask[min(N - 25, int(0.78 * N)):] = True
        ringing = np.sqrt((hf[:, ring_mask] ** 2).mean(axis=1))

    elif kind == "peakforce":
        # Bruker PeakForce 255-pt curve: peak in 45..115, retract adhesion in ip..200, far in 199..249
        p_lo, p_hi = 45, min(115, N - 40)
        ip = p_lo + G0[:, p_lo:p_hi].argmax(axis=1)
        peak = G0[np.arange(M), ip]
        ret_w = np.where((X_idx[None, :] >= ip[:, None]) & (X_idx[None, :] < min(200, N)), G0, np.inf)
        ia = ret_w.argmin(axis=1)
        adh = -ret_w.min(axis=1)

        after_p = X_idx[None, :] >= ip[:, None]
        neg = G0 < 0.0
        has_neg = (neg & after_p).any(axis=1)
        i0 = np.where(has_neg, (neg & after_p).argmax(axis=1), np.minimum(ip + 20, N - 1))
        back = (~neg) & (X_idx[None, :] > ia[:, None])
        i1 = np.where(back.any(axis=1), back.argmax(axis=1), N - 1)

        well = (X_idx[None, :] >= i0[:, None]) & (X_idx[None, :] <= i1[:, None])
        P = np.clip(-G0, 0.0, None) * well
        dd = np.diff(d0, axis=1)
        adh_work = np.abs(((P[:, 1:] + P[:, :-1]) * 0.5 * dd).sum(axis=1))
        dissipation = np.abs(np.trapezoid(G0, d0, axis=1))

        k_sp = float(meta.get("k_N_m", 4.0))
        d_drive = d0 - G0 / max(k_sp, 1e-6)
        stiff = np.zeros(M, dtype=np.float64)
        mod_proxy = np.zeros(M, dtype=np.float64)
        for i in range(M):
            s0 = min(int(ip[i]) + 2, N - 8)
            s1 = min(max(int(i0[i]), s0 + 6), min(s0 + 22, N - 1))
            xd = d_drive[i, s0:s1]
            xg = d0[i, s0:s1]
            yg = G0[i, s0:s1]
            if len(xd) >= 3 and np.ptp(xd) > 1e-6:
                vx = xd - xd.mean()
                stiff[i] = abs(np.dot(vx, yg - yg.mean()) / (np.dot(vx, vx) + 1e-12))
            if len(xg) >= 3 and np.ptp(xg) > 1e-6:
                y23 = np.clip(yg + max(adh[i], 0.0), 0.0, None) ** (2.0 / 3.0)
                vx = xg - xg.mean()
                sl = np.dot(vx, y23 - y23.mean()) / (np.dot(vx, vx) + 1e-12)
                mod_proxy[i] = (abs(sl) ** 1.5)

        smooth_G = uniform_filter1d(G0, size=7, axis=1, mode="nearest")
        hf = G0 - smooth_G
        ringing = np.sqrt((hf[:, far_mask] ** 2).mean(axis=1))

    elif kind == "forcevolume":
        na = int(meta.get("na", N // 2))
        nr = N - na
        A = G[:, :na]
        R = G0[:, na:]
        dR = d0[:, na:]
        dA = d0[:, :na]

        # Peak near turnaround (last 10% of approach or first 15% of retract)
        peak = np.nanmax(G[:, max(0, na - max(8, na // 8)):na + max(8, nr // 8)], axis=1)
        peak = np.nan_to_num(peak, nan=0.0)
        # Retract adhesion minimum (exclude last 10% far tail)
        r_end = max(10, int(0.92 * nr))
        ia = R[:, :r_end].argmin(axis=1)
        adh = -R[:, :r_end].min(axis=1)

        # Zero crossing after peak (first sample where R < 0)
        neg_r = R < 0.0
        r_idx = np.arange(nr)
        i0 = np.where(neg_r.any(axis=1), neg_r.argmax(axis=1), min(max(6, nr // 8), nr - 1))
        back_r = (~neg_r) & (r_idx[None, :] > ia[:, None])
        i1 = np.where(back_r.any(axis=1), back_r.argmax(axis=1), nr - 1)

        well = (r_idx[None, :] >= i0[:, None]) & (r_idx[None, :] <= i1[:, None])
        P = np.clip(-R, 0.0, None) * well
        ddR = np.diff(dR, axis=1)
        adh_work = np.abs(((P[:, 1:] + P[:, :-1]) * 0.5 * ddR).sum(axis=1))

        # Dissipation: difference between approach and retract integrated force over common contact span
        span = min(na, nr)
        A_tail = np.nan_to_num(A[:, na - span:], nan=0.0)
        R_head = R[:, :span]
        # Approach goes far->contact, retract goes contact->far, so reverse A_tail to align z
        dz = float(meta.get("ramp_nm", 50.0)) / max(nr, 1)
        dissipation = np.abs((A_tail[:, ::-1] - R_head).sum(axis=1)) * dz

        # Stiffness & DMT modulus proxy on retract contact (0 .. i0) or approach contact tail if retract peak is tiny
        stiff = np.zeros(M, dtype=np.float64)
        mod_proxy = np.zeros(M, dtype=np.float64)
        k_sp = float(meta.get("k_N_m", 0.5))
        dR_drive = dR - R / max(k_sp, 1e-6)
        for i in range(M):
            s1 = int(i0[i])
            if s1 >= 4:
                s0 = 1 if s1 > 6 else 0
                xd = dR_drive[i, s0:s1]
                xg = dR[i, s0:s1]
                yg = R[i, s0:s1]
                if np.ptp(xd) > 1e-6:
                    vx = xd - xd.mean()
                    stiff[i] = abs(np.dot(vx, yg - yg.mean()) / (np.dot(vx, vx) + 1e-12))
                if np.ptp(xg) > 1e-6:
                    y23 = np.clip(yg + max(adh[i], 0.0), 0.0, None) ** (2.0 / 3.0)
                    vx = xg - xg.mean()
                    sl = np.dot(vx, y23 - y23.mean()) / (np.dot(vx, vx) + 1e-12)
                    mod_proxy[i] = (abs(sl) ** 1.5)
            else:
                # Fallback: retract pull-off slope between 0 and ia (useful when setpoint is near 0)
                e1 = max(4, min(int(ia[i]), nr - 1))
                xd = dR_drive[i, :e1]
                yg = R[i, :e1]
                if np.ptp(xd) > 1e-6:
                    vx = xd - xd.mean()
                    stiff[i] = abs(np.dot(vx, yg - yg.mean()) / (np.dot(vx, vx) + 1e-12))
                    mod_proxy[i] = stiff[i]

        # Ringing: high-frequency RMS in post-pull-off far tail of retract
        smooth_R = uniform_filter1d(R, size=min(7, max(3, nr // 15)), axis=1, mode="nearest")
        hf_R = R - smooth_R
        tail0 = max(0, nr - max(10, nr // 4))
        ringing = np.sqrt((hf_R[:, tail0:] ** 2).mean(axis=1))
    else:
        raise ValueError(kind)

    # --- Curve shape PCA components (4 components on retract/full curve, subsampled to <=150 pts for speed) ---
    if kind == "forcevolume":
        na = int(meta.get("na", N // 2))
        # Use retract curve (always complete, rich in contact + pull-off + ringing) plus last half of approach if clean
        C_shape = G0[:, na:]
    else:
        C_shape = G0
    if C_shape.shape[1] > 150:
        idx_sub = np.round(np.linspace(0, C_shape.shape[1] - 1, 150)).astype(int)
        C_shape = C_shape[:, idx_sub]
    scale = max(float(np.nanmedian(np.ptp(C_shape[valid], axis=1))), 1e-6)
    C_norm = C_shape / scale
    if pca_model is None:
        pca_model = PCA(n_components=4, random_state=0)
        pca_model.fit(C_norm[valid])
    pca_scores = pca_model.transform(C_norm)

    # Assemble 10-channel feature matrix
    X_flat = np.column_stack([
        adh, stiff, mod_proxy, adh_work, dissipation, ringing,
        pca_scores[:, 0], pca_scores[:, 1], pca_scores[:, 2], pca_scores[:, 3],
    ])
    X_flat = np.nan_to_num(X_flat, nan=0.0, posinf=0.0, neginf=0.0)
    X_grid = X_flat.reshape(ny, nx, -1)

    # Impute bad curves with 3x3 local spatial median so glitches never form fake clusters
    if bad_2d.any():
        for j in range(X_grid.shape[2]):
            med_j = median_filter(X_grid[:, :, j], size=3, mode="nearest")
            X_grid[:, :, j] = np.where(bad_2d, med_j, X_grid[:, :, j])

    # Gentle winsorization (0.1%..99.9%) over in-contact pixels ONLY
    in_c = (~non_contact_2d)
    for j in range(X_grid.shape[2]):
        vals = X_grid[:, :, j][in_c] if in_c.sum() > 20 else X_grid[:, :, j].ravel()
        lo, hi = np.percentile(vals, [0.1, 99.9])
        if hi > lo:
            X_grid[:, :, j] = np.clip(X_grid[:, :, j], lo, hi)

    # --- Topography slope & scan-line drift diagnostics + slope residualization ---
    slope_mag = None
    slope_r2 = {}
    X_slope_corr = X_grid.copy()
    valid_fit = (~non_contact_2d).ravel()
    if topo is not None and np.isfinite(topo).all() and np.std(topo) > 1e-9 and valid_fit.sum() > 30:
        gy, gx = np.gradient(topo)
        slope_mag = np.hypot(gy, gx)
        s_flat = slope_mag.ravel()
        s_cap = np.percentile(s_flat[valid_fit], 99.0)
        s_c = np.clip(s_flat, 0.0, max(s_cap, 1e-9))
        A_sl = np.column_stack([np.ones_like(s_c), s_c, s_c ** 2])
        for j, fn in enumerate(CORE_FEATURE_NAMES):
            y = X_grid[:, :, j].ravel()
            vy = np.var(y[valid_fit])
            if vy < 1e-12:
                slope_r2[fn] = 0.0
                continue
            coef, *_ = np.linalg.lstsq(A_sl[valid_fit], y[valid_fit], rcond=None)
            yhat = A_sl @ coef
            r2 = float(np.clip(1.0 - np.var(y[valid_fit] - yhat[valid_fit]) / vy, 0.0, 1.0))
            slope_r2[fn] = r2
            X_slope_corr[:, :, j] = (y - (yhat - np.mean(yhat[valid_fit]))).reshape(ny, nx)
    else:
        for fn in CORE_FEATURE_NAMES:
            slope_r2[fn] = 0.0

    # Row-drift diagnostic (quadratic R^2 vs row index)
    row_y = np.repeat(np.linspace(-1.0, 1.0, ny), nx)
    A_row = np.column_stack([np.ones_like(row_y), row_y, row_y ** 2])
    row_r2 = {}
    for j, fn in enumerate(CORE_FEATURE_NAMES):
        y = X_grid[:, :, j].ravel()
        vy = np.var(y[valid_fit]) if valid_fit.sum() > 30 else np.var(y)
        if vy < 1e-12:
            row_r2[fn] = 0.0
            continue
        coef, *_ = np.linalg.lstsq(A_row[valid_fit], y[valid_fit], rcond=None)
        yhat = A_row @ coef
        row_r2[fn] = float(np.clip(1.0 - np.var(y[valid_fit] - yhat[valid_fit]) / vy, 0.0, 1.0))

    diag = dict(
        bad_count=int(bad_2d.sum()),
        bad_frac=float(bad_2d.mean()),
        non_contact_count=int(non_contact_2d.sum()),
        non_contact_frac=float(non_contact_2d.mean()),
        curve_range_med=float(scale),
        baseline_noise_med=float(np.nanmedian(b_std[valid])),
        slope_r2=slope_r2,
        slope_r2_max=float(max(slope_r2.values())),
        row_r2=row_r2,
        row_r2_max=float(max(row_r2.values())),
        pca_explained=pca_model.explained_variance_ratio_.tolist(),
    )

    return dict(
        X_raw=X_grid,
        X_slope_corr=X_slope_corr,
        feature_names=list(CORE_FEATURE_NAMES),
        peak_map=peak.reshape(ny, nx),
        bad_mask=bad_2d,
        non_contact_mask=non_contact_2d,
        slope_mag=slope_mag,
        diagnostics=diag,
        pca_model=pca_model,
    )


def standardize_grid(X, ref_mean=None, ref_std=None):
    """Robust-safe standardization of (ny, nx, D) feature grid."""
    ny, nx, D = X.shape
    flat = X.reshape(-1, D)
    if ref_mean is None:
        ref_mean = flat.mean(axis=0)
    if ref_std is None:
        ref_std = flat.std(axis=0)
    ref_std = np.where(ref_std > 1e-9, ref_std, 1.0)
    Z = ((flat - ref_mean) / ref_std).reshape(ny, nx, D)
    return Z, ref_mean, ref_std


def joint_bilateral_smooth(Z, radius=2, sigma_s=1.2, sigma_r=1.3):
    """Edge-preserving joint bilateral filter in D-dimensional standardized feature space.
    Preserves sharp material boundaries while denoising homogeneous regions.
    """
    ny, nx, D = Z.shape
    out = np.zeros_like(Z)
    wsum = np.zeros((ny, nx), dtype=np.float64)
    Zp = np.pad(Z, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    denom_r = 2.0 * D * (sigma_r ** 2)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ws = np.exp(-(dy * dy + dx * dx) / (2.0 * sigma_s * sigma_s))
            neigh = Zp[radius + dy:radius + dy + ny, radius + dx:radius + dx + nx, :]
            diff2 = np.sum((neigh - Z) ** 2, axis=2)
            w = ws * np.exp(-diff2 / denom_r)
            out += w[:, :, None] * neigh
            wsum += w
    return out / np.maximum(wsum[:, :, None], 1e-12)


def align_passes(Za, Zb, max_shift=6):
    """Find integer shift (dy, dx) aligning Pass B to Pass A by maximizing mean correlation
    across key standardized feature channels (adhesion, stiffness, work, pca_1).
    Returns (dy, dx), best_corr, Zb_aligned, valid_overlap_mask.
    """
    ny, nx, D = Za.shape
    # Use adhesion (0), stiffness (1), adh_work (3), pca_1 (6) for robust alignment
    ch = [c for c in (0, 1, 3, 6) if c < D]
    A = Za[:, :, ch]
    B = Zb[:, :, ch]
    best_score = -2.0
    best_shift = (0, 0)

    for dy in range(-max_shift, max_shift + 1):
        y0a, y1a = max(0, dy), min(ny, ny + dy)
        y0b, y1b = max(0, -dy), min(ny, ny - dy)
        if y1a - y0a < max(8, ny // 2):
            continue
        for dx in range(-max_shift, max_shift + 1):
            x0a, x1a = max(0, dx), min(nx, nx + dx)
            x0b, x1b = max(0, -dx), min(nx, nx - dx)
            if x1a - x0a < max(8, nx // 2):
                continue
            sa = A[y0a:y1a, x0a:x1a].reshape(-1, len(ch))
            sb = B[y0b:y1b, x0b:x1b].reshape(-1, len(ch))
            # Mean Pearson r across channels
            sa_c = sa - sa.mean(axis=0, keepdims=True)
            sb_c = sb - sb.mean(axis=0, keepdims=True)
            num = (sa_c * sb_c).sum(axis=0)
            den = np.sqrt((sa_c ** 2).sum(axis=0) * (sb_c ** 2).sum(axis=0)) + 1e-12
            r = float(np.mean(num / den))
            if r > best_score:
                best_score = r
                best_shift = (dy, dx)

    dy, dx = best_shift
    # Shift B so that B_aligned[y, x] corresponds to A[y, x] (i.e. B_aligned[y, x] = B[y - dy, x - dx])
    Zb_al = np.empty_like(Zb)
    valid_ov = np.zeros((ny, nx), dtype=bool)
    y0a, y1a = max(0, dy), min(ny, ny + dy)
    y0b, y1b = max(0, -dy), min(ny, ny - dy)
    x0a, x1a = max(0, dx), min(nx, nx + dx)
    x0b, x1b = max(0, -dx), min(nx, nx - dx)
    # Fill border with nearest valid edge, track exact overlap in valid_ov
    Zb_al[:] = Zb
    Zb_al[y0a:y1a, x0a:x1a] = Zb[y0b:y1b, x0b:x1b]
    valid_ov[y0a:y1a, x0a:x1a] = True
    return best_shift, best_score, Zb_al, valid_ov


def split_even_odd_features(feat_dict):
    """For single-pass maps (e.g. Force Volume), build Pass A (even rows) and Pass B (odd rows)
    on matching (ny//2, nx, D) grids.
    """
    X_raw = feat_dict["X_raw"]
    X_sc = feat_dict["X_slope_corr"]
    ny = X_raw.shape[0]
    m = (ny // 2) * 2
    out_a = dict(
        X_raw=X_raw[0:m:2],
        X_slope_corr=X_sc[0:m:2],
        slope_mag=feat_dict["slope_mag"][0:m:2] if feat_dict["slope_mag"] is not None else None,
        bad_mask=feat_dict["bad_mask"][0:m:2],
        non_contact_mask=feat_dict["non_contact_mask"][0:m:2],
    )
    out_b = dict(
        X_raw=X_raw[1:m:2],
        X_slope_corr=X_sc[1:m:2],
        slope_mag=feat_dict["slope_mag"][1:m:2] if feat_dict["slope_mag"] is not None else None,
        bad_mask=feat_dict["bad_mask"][1:m:2],
        non_contact_mask=feat_dict["non_contact_mask"][1:m:2],
    )
    return out_a, out_b

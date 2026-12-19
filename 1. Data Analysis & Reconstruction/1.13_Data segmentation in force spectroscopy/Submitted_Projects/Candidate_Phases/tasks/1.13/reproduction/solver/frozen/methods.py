"""Segmentation baselines, competing k-selection rules, our Verified Physical Regions (VPR)
material-count estimator, segmentation metrics, and boundary uncertainty map.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np
from scipy.ndimage import binary_erosion, binary_dilation, label as cc_label, uniform_filter
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score, roc_auc_score
from sklearn.decomposition import PCA

import features as feat_mod


# ---------------------------------------------------------------------------
# Helpers: label matching, IoU, spatial metrics, Otsu, bimodality
# ---------------------------------------------------------------------------

def match_labels(y_ref, y_pred, valid_mask=None):
    """Hungarian-match y_pred labels to y_ref labels maximizing pixel overlap.
    Returns remapped y_pred, per-class Dice dict, macro_iou, min_iou.
    """
    if valid_mask is not None:
        a = y_ref[valid_mask].ravel()
        b = y_pred[valid_mask].ravel()
    else:
        a = y_ref.ravel()
        b = y_pred.ravel()
    ca = np.unique(a[a >= 0])
    cb = np.unique(b[b >= 0])
    if len(ca) == 0 or len(cb) == 0:
        return y_pred.copy(), {}, 0.0, 0.0

    cm = np.zeros((len(ca), len(cb)), dtype=np.int64)
    for i, la in enumerate(ca):
        ma = (a == la)
        for j, lb in enumerate(cb):
            cm[i, j] = int(np.sum(ma & (b == lb)))
    ri, ci = linear_sum_assignment(-cm)
    mapping = {int(cb[j]): int(ca[i]) for i, j in zip(ri, ci)}
    next_id = int(ca.max()) + 1
    for lb in cb:
        if int(lb) not in mapping:
            mapping[int(lb)] = next_id
            next_id += 1

    remapped = np.full_like(y_pred, -1)
    for old, new in mapping.items():
        remapped[y_pred == old] = new

    dices = {}
    ious = []
    for i, la in enumerate(ca):
        ma = (a == la)
        mb = (remapped[valid_mask].ravel() == la) if valid_mask is not None else (remapped.ravel() == la)
        inter = int(np.sum(ma & mb))
        sa, sb = int(ma.sum()), int(mb.sum())
        dices[int(la)] = 2.0 * inter / max(sa + sb, 1)
        ious.append(inter / max(sa + sb - inter, 1))
    return remapped, dices, float(np.mean(ious)), float(np.min(ious))


def otsu_threshold_1d(vals):
    """Standard 1D Otsu threshold on finite values."""
    v = vals[np.isfinite(vals)]
    if len(v) < 4 or np.ptp(v) < 1e-12:
        return float(np.median(v)) if len(v) else 0.0
    hist, edges = np.histogram(v, bins=128)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w = hist.astype(np.float64)
    w = w / np.maximum(w.sum(), 1.0)
    w0 = np.cumsum(w)
    w1 = 1.0 - w0
    mu = np.cumsum(w * centers)
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = mu / np.maximum(w0, 1e-12)
        mu1 = (mu_t - mu) / np.maximum(w1, 1e-12)
        var_b = w0 * w1 * (mu0 - mu1) ** 2
    idx = int(np.nanargmax(var_b[:-1]))
    return float(centers[idx])


def neighbor_agreement(img, valid_mask=None):
    """4-neighbor label agreement and shuffled-chance baseline on valid pixels."""
    if valid_mask is None:
        valid_mask = (img >= 0)
    h_ok = valid_mask[:, 1:] & valid_mask[:, :-1]
    v_ok = valid_mask[1:, :] & valid_mask[:-1, :]
    h_eq = (img[:, 1:] == img[:, :-1])[h_ok]
    v_eq = (img[1:, :] == img[:-1, :])[v_ok]
    all_eq = np.concatenate([h_eq, v_eq])
    nb = float(all_eq.mean()) if len(all_eq) else 0.0
    vals = img[valid_mask]
    if len(vals) == 0:
        return 0.0, 0.0
    _, cnts = np.unique(vals, return_counts=True)
    p = cnts / cnts.sum()
    chance = float(np.sum(p * p))
    return nb, chance


def spatial_autocorr_top(Z, valid_mask, top_n=3):
    """Mean 4-neighbor Pearson correlation of the top_n most spatially correlated channels."""
    ny, nx, D = Z.shape
    h_ok = valid_mask[:, 1:] & valid_mask[:, :-1]
    v_ok = valid_mask[1:, :] & valid_mask[:-1, :]
    rs = []
    for j in range(D):
        a = np.concatenate([Z[:, :-1, j][h_ok], Z[:-1, :, j][v_ok]])
        b = np.concatenate([Z[:, 1:, j][h_ok], Z[1:, :, j][v_ok]])
        if len(a) < 20 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
            rs.append(0.0)
        else:
            rs.append(float(np.corrcoef(a, b)[0, 1]))
    rs_sorted = sorted(rs, reverse=True)
    return float(np.mean(rs_sorted[:min(top_n, len(rs_sorted))])), rs


def _valley_and_drift_metrics(Z_unsm_flat, row_y_flat, mask_i, mask_j):
    """Compute pairwise 1D Fisher-projection metrics between two clusters i and j on unsmoothed features:
      - cohen_d: standardized mean separation along Fisher axis
      - valley_ratio: histogram density at midpoint / min(peak_i, peak_j) (lower = sharper valley)
      - row_r2_proj: quadratic R^2 of Fisher projection against scan-row index y
      - detrended_d: Cohen's d after removing smooth quadratic row trend
      - eta2: between-cluster variance fraction along Fisher axis
    """
    Xi = Z_unsm_flat[mask_i]
    Xj = Z_unsm_flat[mask_j]
    if len(Xi) < 5 or len(Xj) < 5:
        return dict(cohen_d=0.0, valley_ratio=1.0, row_r2_proj=0.0, detrended_d=0.0, eta2=0.0)

    mu_i = Xi.mean(axis=0)
    mu_j = Xj.mean(axis=0)
    w = mu_j - mu_i
    wn = np.linalg.norm(w)
    if wn < 1e-9:
        return dict(cohen_d=0.0, valley_ratio=1.0, row_r2_proj=0.0, detrended_d=0.0, eta2=0.0)
    w = w / wn

    pi = Xi @ w
    pj = Xj @ w
    si, sj = float(np.std(pi)), float(np.std(pj))
    # Pooled within-cluster SD (use unweighted average variance so tiny minority clusters aren't hidden)
    sp = np.sqrt(0.5 * (si * si + sj * sj) + 1e-9)
    cohen_d = float(abs(pj.mean() - pi.mean()) / sp)

    # Between-cluster variance ratio (equal-weight so minority clusters still show true separation)
    both = np.concatenate([pi, pj])
    ni, nj = len(pi), len(pj)
    m_all = both.mean()
    var_tot = float(np.var(both) + 1e-12)
    var_between = (ni * (pi.mean() - m_all) ** 2 + nj * (pj.mean() - m_all) ** 2) / (ni + nj)
    eta2 = float(np.clip(var_between / var_tot, 0.0, 1.0))

    # Valley ratio via smooth 1D histogram (use equal-weighted density of i and j so minority peak is visible)
    lo, hi = np.percentile(both, [1, 99])
    if hi <= lo + 1e-9:
        valley_ratio = 1.0
    else:
        bins = np.linspace(lo, hi, 32)
        hi_c, _ = np.histogram(pi, bins=bins, density=True)
        hj_c, _ = np.histogram(pj, bins=bins, density=True)
        # Equal-weight mixture density detects a dip even for 2% minority islands!
        dens = 0.5 * hi_c + 0.5 * hj_c
        # Smooth slightly
        dens = np.convolve(dens, [0.2, 0.6, 0.2], mode="same")
        centers = 0.5 * (bins[:-1] + bins[1:])
        mi_pos = int(np.argmin(np.abs(centers - np.median(pi))))
        mj_pos = int(np.argmin(np.abs(centers - np.median(pj))))
        a0, a1 = min(mi_pos, mj_pos), max(mi_pos, mj_pos)
        if a1 - a0 >= 2:
            pk_i = float(dens[max(0, a0 - 1):min(len(dens), a0 + 2)].max())
            pk_j = float(dens[max(0, a1 - 1):min(len(dens), a1 + 2)].max())
            val_mid = float(dens[a0:a1 + 1].min())
            denom = min(pk_i, pk_j)
            valley_ratio = float(val_mid / denom) if denom > 1e-9 else 1.0
        else:
            valley_ratio = 1.0
        if not np.isfinite(valley_ratio):
            valley_ratio = 1.0

    # Smooth quadratic row-drift test along Fisher axis
    ry = np.concatenate([row_y_flat[mask_i], row_y_flat[mask_j]])
    A_r = np.column_stack([np.ones_like(ry), ry, ry ** 2])
    coef, *_ = np.linalg.lstsq(A_r, both, rcond=None)
    yhat = A_r @ coef
    row_r2_proj = float(np.clip(1.0 - np.var(both - yhat) / var_tot, 0.0, 1.0))
    res = both - yhat
    ri, rj = res[:ni], res[ni:]
    sp_r = np.sqrt(0.5 * (np.var(ri) + np.var(rj)) + 1e-9)
    detrended_d = float(abs(rj.mean() - ri.mean()) / sp_r)

    return dict(
        cohen_d=cohen_d,
        valley_ratio=valley_ratio,
        row_r2_proj=row_r2_proj,
        detrended_d=detrended_d,
        eta2=eta2,
    )


# ---------------------------------------------------------------------------
# Unified map preparation (Pass A + aligned Pass B + smoothed features)
# ---------------------------------------------------------------------------

def prepare_map(M, smooth=True, slope_correct=False, radius=2, sigma_s=1.2, sigma_r=1.35):
    """Extract features for Pass A and Pass B, align passes, compute repeat correlations,
    and produce standardized raw + smoothed grids.
    By default slope_correct=False for clustering so raised/rough real domains keep their
    bimodal contrast, while slope-residualized features are always kept for the Slope-Artifact Gate.
    """
    fa = feat_mod.extract_pass_features(M["F_a"], M["d_a"], M["topo_a"], M["kind"], M["meta"])
    key_x = "X_slope_corr" if slope_correct else "X_raw"
    valid_a = ~fa["non_contact_mask"]

    if M["F_b"] is not None:
        fb = feat_mod.extract_pass_features(M["F_b"], M["d_b"], M["topo_b"], M["kind"], M["meta"], pca_model=None)
        fb_shared = feat_mod.extract_pass_features(M["F_b"], M["d_b"], M["topo_b"], M["kind"], M["meta"], pca_model=fa["pca_model"])
        valid_b = ~fb["non_contact_mask"]

        Za_unsm, mu_a, sd_a = feat_mod.standardize_grid(fa[key_x])
        Zb_al_src, _, _ = feat_mod.standardize_grid(fb_shared[key_x])
        shift, align_corr, Zb_shared_al, valid_ov = feat_mod.align_passes(Za_unsm, Zb_al_src, max_shift=6)

        Zb_ind_unsm, _, _ = feat_mod.standardize_grid(fb[key_x])
        Zb_ind_al = _apply_shift(Zb_ind_unsm, shift)
        valid_b_al = _apply_shift(valid_b.astype(np.float64), shift) > 0.5
        valid_ov = valid_ov & valid_a & valid_b_al

        # Slope-residualized grid for slope-artifact verification gate
        Za_slcorr, _, _ = feat_mod.standardize_grid(fa["X_slope_corr"])
        Za_nosl, _, _ = feat_mod.standardize_grid(fa["X_raw"])
        slope_a = fa["slope_mag"]
        pass_mode = M["pass_mode"]

        full_valid = valid_a
        full_Za_unsm = Za_unsm
        full_Za_slcorr = Za_slcorr
        full_Za_nosl = Za_nosl
        full_slope = slope_a
        full_X_raw = fa["X_raw"]
        full_peak = fa["peak_map"]
        full_bad = fa["bad_mask"]
        full_nc = fa["non_contact_mask"]
    else:
        pa, pb = feat_mod.split_even_odd_features(fa)
        valid_a = ~pa["non_contact_mask"]
        valid_b = ~pb["non_contact_mask"]
        Za_unsm, _, _ = feat_mod.standardize_grid(pa[key_x])
        Zb_ind_unsm, _, _ = feat_mod.standardize_grid(pb[key_x])
        shift, align_corr, Zb_shared_al, valid_ov = feat_mod.align_passes(Za_unsm, Zb_ind_unsm, max_shift=1)
        Zb_ind_al = Zb_shared_al
        valid_b_al = _apply_shift(valid_b.astype(np.float64), shift) > 0.5
        valid_ov = valid_ov & valid_a & valid_b_al

        Za_slcorr, _, _ = feat_mod.standardize_grid(pa["X_slope_corr"])
        Za_nosl, _, _ = feat_mod.standardize_grid(pa["X_raw"])
        slope_a = pa["slope_mag"]
        pass_mode = "evenodd"

        full_valid = ~fa["non_contact_mask"]
        full_Za_unsm, _, _ = feat_mod.standardize_grid(fa[key_x])
        full_Za_slcorr, _, _ = feat_mod.standardize_grid(fa["X_slope_corr"])
        full_Za_nosl, _, _ = feat_mod.standardize_grid(fa["X_raw"])
        full_slope = fa["slope_mag"]
        full_X_raw = fa["X_raw"]
        full_peak = fa["peak_map"]
        full_bad = fa["bad_mask"]
        full_nc = fa["non_contact_mask"]

    Za_unsm = _restandardize_valid(Za_unsm, valid_a)
    Zb_shared_al = _restandardize_valid(Zb_shared_al, valid_ov)
    Zb_ind_al = _restandardize_valid(Zb_ind_al, valid_ov)
    Za_slcorr = _restandardize_valid(Za_slcorr, valid_a)
    Za_nosl = _restandardize_valid(Za_nosl, valid_a)
    full_Za_unsm = _restandardize_valid(full_Za_unsm, full_valid)
    full_Za_slcorr = _restandardize_valid(full_Za_slcorr, full_valid)
    full_Za_nosl = _restandardize_valid(full_Za_nosl, full_valid)

    # Channel-wise cross-pass correlation r_pass (computed on UNSMOOTHED aligned passes!)
    D = Za_unsm.shape[2]
    r_pass_ch = []
    sigma_rep_ch = []
    for j in range(D):
        a = Za_unsm[:, :, j][valid_ov]
        b = Zb_shared_al[:, :, j][valid_ov]
        if len(a) < 20 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
            r_pass_ch.append(0.0)
            sigma_rep_ch.append(1.0)
        else:
            r_pass_ch.append(float(np.corrcoef(a, b)[0, 1]))
            diff = (a - b) / np.sqrt(2.0)
            mad = float(np.median(np.abs(diff - np.median(diff))) * 1.4826)
            sigma_rep_ch.append(max(mad, 0.05))

    # Spatial autocorrelation on unsmoothed raw AND slope-residualized full maps
    r_spatial_top3, r_spatial_ch = spatial_autocorr_top(full_Za_unsm, full_valid, top_n=3)
    r_spatial_sc_top3, _ = spatial_autocorr_top(full_Za_slcorr, full_valid, top_n=3)

    if smooth:
        Za_sm = feat_mod.joint_bilateral_smooth(Za_unsm, radius=radius, sigma_s=sigma_s, sigma_r=sigma_r)
        Zb_sm = feat_mod.joint_bilateral_smooth(Zb_ind_al, radius=radius, sigma_s=sigma_s, sigma_r=sigma_r)
        full_Za_sm = feat_mod.joint_bilateral_smooth(full_Za_unsm, radius=radius, sigma_s=sigma_s, sigma_r=sigma_r)
    else:
        Za_sm = Za_unsm.copy()
        Zb_sm = Zb_ind_al.copy()
        full_Za_sm = full_Za_unsm.copy()

    return dict(
        name=M["name"],
        kind=M["kind"],
        pass_mode=pass_mode,
        ny=M["ny"], nx=M["nx"],
        shift=shift,
        align_corr=float(align_corr),
        r_pass_ch=r_pass_ch,
        r_pass_max=float(max(r_pass_ch)),
        r_pass_top3=float(np.mean(sorted(r_pass_ch, reverse=True)[:3])),
        sigma_rep_ch=sigma_rep_ch,
        r_spatial_top3=r_spatial_top3,
        r_spatial_sc_top3=r_spatial_sc_top3,
        r_spatial_ch=r_spatial_ch,
        Za_unsm=Za_unsm,
        Zb_shared_al=Zb_shared_al,
        Za_sm=Za_sm,
        Zb_sm=Zb_sm,
        Za_slcorr=Za_slcorr,
        Za_nosl=Za_nosl,
        valid_a=valid_a,
        valid_ov=valid_ov,
        slope_a=slope_a,
        full_Za_unsm=full_Za_unsm,
        full_Za_sm=full_Za_sm,
        full_Za_slcorr=full_Za_slcorr,
        full_Za_nosl=full_Za_nosl,
        full_valid=full_valid,
        full_slope=full_slope,
        full_X_raw=full_X_raw,
        full_peak=full_peak,
        full_bad=full_bad,
        full_nc=full_nc,
        diagnostics=fa["diagnostics"],
        feature_names=fa["feature_names"],
    )


def _apply_shift(arr, shift):
    dy, dx = shift
    out = arr.copy()
    ny, nx = arr.shape[:2]
    y0a, y1a = max(0, dy), min(ny, ny + dy)
    y0b, y1b = max(0, -dy), min(ny, ny - dy)
    x0a, x1a = max(0, dx), min(nx, nx + dx)
    x0b, x1b = max(0, -dx), min(nx, nx - dx)
    out[y0a:y1a, x0a:x1a] = arr[y0b:y1b, x0b:x1b]
    return out


def _restandardize_valid(Z, valid):
    out = Z.copy()
    if valid.sum() < 20:
        return out
    for j in range(Z.shape[2]):
        v = Z[:, :, j][valid]
        m, s = float(v.mean()), float(v.std())
        if s > 1e-9:
            out[:, :, j] = (Z[:, :, j] - m) / s
        else:
            out[:, :, j] = 0.0
    return out


def _weighted_subspace(Z, r_pass_ch, min_r=0.12):
    """Build repeatability-weighted feature space so pure-noise channels do not drown out
    real (or small 1-5% minority) mechanical phases.
    """
    r = np.array(r_pass_ch, dtype=np.float64)
    keep = np.where(r >= min_r)[0]
    if len(keep) < 2:
        keep = np.argsort(r)[::-1][:3]
    w = np.sqrt(np.clip(r[keep], 0.05, 1.0))
    return Z[:, :, keep] * w[None, None, :], keep, w


def _fit_gmm_grid(Z, valid_mask, k, seed=0):
    """Fit GMM on valid pixels of (ny, nx, D), returning labels (ny, nx) (-1 outside valid),
    posterior probs (ny, nx, k), and fitted model.
    """
    ny, nx, D = Z.shape
    X = Z[valid_mask]
    gmm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        reg_covar=5e-3,
        n_init=4,
        max_iter=150,
        random_state=seed,
    )
    gmm.fit(X)
    lab = np.full((ny, nx), -1, dtype=int)
    probs = np.zeros((ny, nx, k), dtype=np.float64)
    lab[valid_mask] = gmm.predict(X)
    probs[valid_mask] = gmm.predict_proba(X)
    return lab, probs, gmm


# ---------------------------------------------------------------------------
# Baselines & Competing Material-Count Rules
# ---------------------------------------------------------------------------

def run_baselines(P, M=None, k_max=6):
    """Run all competing baseline rules on prepared map P:
      - otsu_adhesion (always k=2)
      - old_k4 (t113_segment.py style k=4 on unsmoothed 5 physical features)
      - kmeans_silhouette (argmax sil over k=2..k_max)
      - gmm_bic (argmin BIC over k=1..k_max)
      - gap_stat (Tibshirani 1-SE over k=1..k_max, supports k=1)
      - resample_stability (max spatial-block resampling ARI over k=2..k_max)
      - pass_agreement (max aligned Pass A vs Pass B ARI over k=2..k_max)
    """
    valid = P["full_valid"]
    ny, nx = P["ny"], P["nx"]
    Z_sm = P["full_Za_sm"]
    X_sm = Z_sm[valid]
    rng = np.random.default_rng(0)

    out = {}

    # 1. Otsu on adhesion (channel 0 of raw features)
    adh = P["full_X_raw"][:, :, 0]
    thr = otsu_threshold_1d(adh[valid])
    lab_otsu = np.full((ny, nx), -1, dtype=int)
    lab_otsu[valid] = (adh[valid] > thr).astype(int)
    out["otsu_adhesion"] = dict(k=2, labels=lab_otsu, threshold=thr)

    # 2. Old 1.13 baseline (k=4 KMeans on 5 unsmoothed physical features: peak, adh, work/width, diss, stiff)
    X5 = np.stack([
        P["full_peak"],
        P["full_X_raw"][:, :, 0],  # adhesion
        P["full_X_raw"][:, :, 3],  # adh_work
        P["full_X_raw"][:, :, 4],  # dissipation
        P["full_X_raw"][:, :, 1],  # stiffness
    ], axis=2)
    Z5, _, _ = feat_mod.standardize_grid(X5)
    Z5 = _restandardize_valid(Z5, valid)
    km4 = KMeans(4, n_init=10, random_state=0).fit_predict(Z5[valid])
    lab_k4 = np.full((ny, nx), -1, dtype=int)
    lab_k4[valid] = km4
    out["old_k4"] = dict(k=4, labels=lab_k4)

    # 3. KMeans + Silhouette (k=2..k_max) on Z_sm
    sil_scores = {}
    km_labs = {}
    ss = min(3000, len(X_sm))
    for k in range(2, k_max + 1):
        lk = KMeans(k, n_init=10, random_state=0).fit_predict(X_sm)
        sil_scores[k] = float(silhouette_score(X_sm, lk, sample_size=ss, random_state=0))
        img = np.full((ny, nx), -1, dtype=int)
        img[valid] = lk
        km_labs[k] = img
    k_sil = max(sil_scores, key=sil_scores.get)
    out["kmeans_silhouette"] = dict(k=int(k_sil), labels=km_labs[k_sil], scores=sil_scores)

    # 4. GMM BIC (k=1..k_max) on Z_sm (fit on up to 6000 pixels for speed)
    bic_scores = {}
    gmm_labs = {}
    fit_idx = rng.choice(len(X_sm), size=min(6000, len(X_sm)), replace=False)
    X_fit = X_sm[fit_idx]
    for k in range(1, k_max + 1):
        gmm = GaussianMixture(k, covariance_type="full", reg_covar=5e-3, n_init=3, max_iter=120, random_state=0).fit(X_fit)
        bic_scores[k] = float(gmm.bic(X_sm))
        img = np.full((ny, nx), -1, dtype=int)
        img[valid] = gmm.predict(X_sm)
        gmm_labs[k] = img
    k_bic = min(bic_scores, key=bic_scores.get)
    out["gmm_bic"] = dict(k=int(k_bic), labels=gmm_labs[k_bic], scores=bic_scores)

    # 5. Gap Statistic (Tibshirani 1-SE, k=1..k_max) on subsample of X_sm
    n_sub = min(2000, len(X_sm))
    sub_idx = rng.choice(len(X_sm), size=n_sub, replace=False)
    Xs = X_sm[sub_idx]
    # PCA-aligned bounding box reference distribution (standard Tibshirani formulation)
    pca_g = PCA(n_components=min(Xs.shape[1], 6), random_state=0)
    Xp = pca_g.fit_transform(Xs)
    lo, hi = Xp.min(axis=0), Xp.max(axis=0)
    B_ref = 8
    gaps = {}
    sks = {}
    for k in range(1, k_max + 1):
        if k == 1:
            wk = float(np.sum((Xp - Xp.mean(axis=0)) ** 2))
        else:
            km = KMeans(k, n_init=5, random_state=0).fit(Xp)
            wk = float(km.inertia_)
        log_wk = np.log(max(wk, 1e-12))
        ref_logs = []
        for b in range(B_ref):
            U = rng.uniform(lo, hi, size=Xp.shape)
            if k == 1:
                wkb = float(np.sum((U - U.mean(axis=0)) ** 2))
            else:
                wkb = float(KMeans(k, n_init=3, random_state=b).fit(U).inertia_)
            ref_logs.append(np.log(max(wkb, 1e-12)))
        gaps[k] = float(np.mean(ref_logs) - log_wk)
        sks[k] = float(np.std(ref_logs) * np.sqrt(1.0 + 1.0 / B_ref))
    k_gap = k_max
    for k in range(1, k_max):
        if gaps[k] >= gaps[k + 1] - sks[k + 1]:
            k_gap = k
            break
    out["gap_stat"] = dict(
        k=int(k_gap),
        labels=np.where(valid, 0, -1) if k_gap == 1 else km_labs[k_gap],
        gaps=gaps, sks=sks,
    )

    # 6. Spatial-block resampling stability (k=2..k_max)
    by = np.floor(np.linspace(0, 4 - 1e-6, ny)).astype(int)
    bx = np.floor(np.linspace(0, 4 - 1e-6, nx)).astype(int)
    blk = (by[:, None] * 4 + bx[None, :]).ravel()
    val_flat = valid.ravel()
    stab_scores = {}
    for k in range(2, k_max + 1):
        preds = []
        masks = []
        for r in range(6):
            chosen = rng.choice(16, size=12, replace=False)
            m = val_flat & np.isin(blk, chosen)
            if m.sum() < k * 10:
                continue
            km = KMeans(k, n_init=5, random_state=r).fit(Z_sm.reshape(-1, Z_sm.shape[2])[m])
            preds.append(km.predict(Z_sm.reshape(-1, Z_sm.shape[2])))
            masks.append(m)
        aris = []
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                ov = masks[i] & masks[j]
                if ov.sum() > 50:
                    aris.append(float(adjusted_rand_score(preds[i][ov], preds[j][ov])))
        stab_scores[k] = float(np.mean(aris)) if aris else 0.0
    k_stab = max(stab_scores, key=stab_scores.get)
    out["resample_stability"] = dict(k=int(k_stab), labels=km_labs[k_stab], scores=stab_scores)

    # 7. Cross-pass agreement (aligned Pass A vs Pass B ARI, k=2..k_max)
    Za_sm, Zb_sm = P["Za_sm"], P["Zb_sm"]
    va, vov = P["valid_a"], P["valid_ov"]
    pass_aris = {}
    for k in range(2, k_max + 1):
        la = np.full(Za_sm.shape[:2], -1, dtype=int)
        lb = np.full(Zb_sm.shape[:2], -1, dtype=int)
        la[va] = KMeans(k, n_init=8, random_state=0).fit_predict(Za_sm[va])
        lb[vov] = KMeans(k, n_init=8, random_state=0).fit_predict(Zb_sm[vov])
        pass_aris[k] = float(adjusted_rand_score(la[vov], lb[vov]))
    k_pa = max(pass_aris, key=pass_aris.get)
    out["pass_agreement"] = dict(k=int(k_pa), labels=km_labs[k_pa], scores=pass_aris)

    return out


# ---------------------------------------------------------------------------
# Our Rule: VPR (Verified Physical Regions)
# ---------------------------------------------------------------------------

VPR_PRESETS = {
    "strict": dict(
        min_r_spatial=0.14,
        min_r_pass=0.22,
        min_dice=0.70,
        min_pass_ari=0.50,
        min_area=0.010,
        min_coherent_frac=0.65,
        min_nb_rel=0.50,
        min_interior_frac=0.32,
        max_iface_frac=0.42,
        max_slope_auc=0.78,
        min_slope_keep=0.55,
        min_cohen_d=2.10,
        min_detrended_d=1.35,
        max_valley=0.48,
        max_row_r2_drift=0.60,
    ),
    "nominal": dict(
        min_r_spatial=0.10,
        min_r_pass=0.18,
        min_dice=0.60,
        min_pass_ari=0.40,
        min_area=0.006,
        min_coherent_frac=0.55,
        min_nb_rel=0.35,
        min_interior_frac=0.26,
        max_iface_frac=0.48,
        max_slope_auc=0.80,
        min_slope_keep=0.50,
        min_cohen_d=1.70,
        min_detrended_d=1.05,
        max_valley=0.62,
        max_row_r2_drift=0.66,
    ),
    "lenient": dict(
        min_r_spatial=0.07,
        min_r_pass=0.14,
        min_dice=0.48,
        min_pass_ari=0.25,
        min_area=0.004,
        min_coherent_frac=0.45,
        min_nb_rel=0.22,
        min_interior_frac=0.18,
        max_iface_frac=0.55,
        max_slope_auc=0.85,
        min_slope_keep=0.42,
        min_cohen_d=1.35,
        min_detrended_d=0.80,
        max_valley=0.76,
        max_row_r2_drift=0.74,
    ),
}


def _evaluate_candidate_k(P, k, Za_w, Zb_w, Z_unsm_w, Za_slcorr_w, seed=0):
    """Fit independent GMMs on Pass A and aligned Pass B for candidate k,
    and compute all per-cluster physical verification metrics.
    """
    va = P["valid_a"]
    vov = P["valid_ov"]
    ny_p, nx_p = va.shape
    n_valid = int(va.sum())

    la, probs_a, gmm_a = _fit_gmm_grid(Za_w, va, k, seed=seed)
    lb, probs_b, _ = _fit_gmm_grid(Zb_w, vov, k, seed=seed + 17)
    lb_m, dices, macro_iou, min_iou = match_labels(la, lb, valid_mask=vov)
    pass_ari = float(adjusted_rand_score(la[vov], lb_m[vov]))

    slope_a = P["slope_a"]
    has_slope = (slope_a is not None and np.isfinite(slope_a).all() and np.std(slope_a[va]) > 1e-9)
    row_y = np.repeat(np.linspace(-1.0, 1.0, ny_p), nx_p).reshape(ny_p, nx_p)

    Z_unsm_flat = Z_unsm_w.reshape(-1, Z_unsm_w.shape[2])
    Za_slcorr_flat = Za_slcorr_w.reshape(-1, Za_slcorr_w.shape[2])
    row_y_flat = row_y.ravel()
    la_flat = la.ravel()
    va_flat = va.ravel()

    min_comp_px = max(12, int(0.002 * n_valid))
    cross3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)

    clusters = []
    centroids_sc = {}
    for c in range(k):
        mc = (la == c)
        cnt = int(mc.sum())
        area = cnt / max(n_valid, 1)
        dice_c = float(dices.get(c, 0.0))

        # Connectedness
        if cnt > 0:
            comp, n_comp = cc_label(mc)
            sizes = np.bincount(comp.ravel())[1:]
            lcc = int(sizes.max()) if len(sizes) else 0
            coh_frac = float(sizes[sizes >= min_comp_px].sum() / cnt)
        else:
            lcc, coh_frac = 0, 0.0

        # Per-cluster 4-neighbor cohesion excess
        if cnt > 0:
            deg = np.zeros((ny_p, nx_p), dtype=np.float64)
            hit = np.zeros((ny_p, nx_p), dtype=np.float64)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                y0, y1 = max(0, dy), min(ny_p, ny_p + dy)
                x0, x1 = max(0, dx), min(nx_p, nx_p + dx)
                y0n, y1n = max(0, -dy), min(ny_p, ny_p - dy)
                x0n, x1n = max(0, -dx), min(nx_p, nx_p - dx)
                deg[y0:y1, x0:x1] += va[y0n:y1n, x0n:x1n]
                hit[y0:y1, x0:x1] += mc[y0n:y1n, x0n:x1n]
            nb_in_c = float(hit[mc].sum() / max(deg[mc].sum(), 1.0))
            nb_exc = nb_in_c - area
            # Size-normalized cohesion. Raw excess nb_in_c - area cannot exceed
            # 1 - area, so a 0.28 floor rejects every region larger than ~72%
            # (the matrix around a 1-5% island, or an 85% phase).
            nb_rel = float(nb_exc / max(1.0 - area, 1e-3))
        else:
            nb_in_c, nb_exc, nb_rel = 0.0, 0.0, 0.0

        # Interior bulk fraction after 1-px erosion
        if cnt > 0:
            er = binary_erosion(mc, structure=cross3, border_value=1)
            interior_frac = float(er.sum() / cnt)
        else:
            interior_frac = 0.0

        # Interface fraction: fraction of pixels in c whose 5x5 neighborhood touches >=2 OTHER clusters
        if cnt > 0 and k >= 3:
            other_hits = np.zeros((ny_p, nx_p), dtype=int)
            for o in range(k):
                if o == c:
                    continue
                dil_o = binary_dilation(la == o, structure=np.ones((5, 5), dtype=bool))
                other_hits += dil_o.astype(int)
            iface_frac = float((other_hits[mc] >= 2).mean())
        else:
            iface_frac = 0.0

        # Topography slope AUC & slope-residualization retention ratio
        if has_slope and cnt >= 5 and (n_valid - cnt) >= 5:
            y_bin = (la[va] == c).astype(int)
            auc_raw = float(roc_auc_score(y_bin, slope_a[va]))
            slope_auc = max(auc_raw, 1.0 - auc_raw)
            slope_high_auc = auc_raw
            rest = va_flat & (la_flat != c)
            mc_f = (la_flat == c)
            sep_raw = float(np.linalg.norm(Z_unsm_flat[mc_f].mean(0) - Z_unsm_flat[rest].mean(0)))
            sep_sc = float(np.linalg.norm(Za_slcorr_flat[mc_f].mean(0) - Za_slcorr_flat[rest].mean(0)))
            slope_keep = float(sep_sc / max(sep_raw, 1e-6))
        else:
            slope_auc, slope_high_auc, slope_keep = 0.5, 0.5, 1.0

        centroids_sc[c] = Z_unsm_flat[la_flat == c].mean(0) if cnt > 0 else np.zeros(Z_unsm_w.shape[2])

        clusters.append(dict(
            cid=c, count=cnt, area=area, dice=dice_c,
            lcc=lcc, min_comp_px=min_comp_px, coh_frac=coh_frac,
            nb_in_c=nb_in_c, nb_exc=nb_exc, nb_rel=nb_rel,
            interior_frac=interior_frac, iface_frac=iface_frac,
            slope_auc=slope_auc, slope_high_auc=slope_high_auc, slope_keep=slope_keep,
        ))

    # Check if cluster c's centroid lies between two other clusters (mixing-line check for k >= 3)
    for cl in clusters:
        c = cl["cid"]
        between = False
        if k >= 3 and cl["count"] > 0:
            mu_c = centroids_sc[c]
            for i in range(k):
                for j in range(i + 1, k):
                    if i == c or j == c:
                        continue
                    v = centroids_sc[j] - centroids_sc[i]
                    v2 = float(np.dot(v, v))
                    if v2 < 1e-9:
                        continue
                    t = float(np.dot(mu_c - centroids_sc[i], v) / v2)
                    if 0.12 <= t <= 0.88:
                        proj = centroids_sc[i] + t * v
                        perp = float(np.linalg.norm(mu_c - proj) / np.sqrt(v2))
                        if perp < 0.35:
                            between = True
        cl["between_others"] = between

    # Pairwise separability, valley, and drift metrics on UNSMOOTHED Pass A features
    pairwise = {}
    for i in range(k):
        for j in range(i + 1, k):
            pairwise[(i, j)] = _valley_and_drift_metrics(
                Z_unsm_flat, row_y_flat, (la_flat == i), (la_flat == j)
            )

    # Record minimum valley ratio of each cluster to any other cluster
    for cl in clusters:
        c = cl["cid"]
        vals_c = [pairwise[(min(c, o), max(c, o))]["valley_ratio"] for o in range(k) if o != c]
        cl["min_valley"] = float(min(vals_c)) if vals_c else 1.0

    return dict(
        k=k, pass_ari=pass_ari, macro_iou=macro_iou, min_iou=min_iou,
        clusters=clusters, pairwise=pairwise,
        la=la, lb_m=lb_m, probs_a=probs_a, gmm_a=gmm_a,
    )


def _decide_with_preset(P, cand_evals, preset):
    """Apply a VPR gate preset to evaluated candidates k=2..k_max.
    Returns (k_verified, chosen_cand_k, bulk_cids, artifact_reasons, global_reason).
    """
    # Gate 0a: Global spatial coherence & cross-pass repeatability
    if P["r_spatial_top3"] < preset["min_r_spatial"]:
        return 1, 1, [0], {}, f"spatially_incoherent (r_spatial={P['r_spatial_top3']:.3f})"
    if P["r_pass_top3"] < preset["min_r_pass"]:
        return 1, 1, [0], {}, f"no_repeatable_signal (r_pass={P['r_pass_top3']:.3f})"

    # Gate 0b: Global pure-slope control (slope explains raw variance AND removing slope leaves zero spatial structure)
    if (P["diagnostics"]["slope_r2_max"] >= 0.55
            and P["r_spatial_sc_top3"] < preset["min_r_spatial"]):
        return 1, 1, [0], {}, f"pure_topography_slope (slope_r2={P['diagnostics']['slope_r2_max']:.2f}, r_spatial_sc={P['r_spatial_sc_top3']:.3f})"

    best_k_ver = 1
    best_cand = None
    best_bulk = [0]
    best_art = {}
    best_score = -1.0

    for ev in cand_evals:
        k = ev["k"]
        if ev["pass_ari"] < preset["min_pass_ari"]:
            continue

        bulk = []
        artifacts = {}
        noise_fail = False
        for cl in ev["clusters"]:
            c = cl["cid"]
            # Gate 1: Repeatability across passes
            if cl["dice"] < preset["min_dice"]:
                noise_fail = True
                artifacts[c] = f"low_repeat_dice({cl['dice']:.2f})"
                continue
            # Gate 2: Connected spatial regions
            if (cl["area"] < preset["min_area"] or cl["lcc"] < cl["min_comp_px"]
                    or cl["coh_frac"] < preset["min_coherent_frac"] or cl["nb_rel"] < preset["min_nb_rel"]):
                noise_fail = True
                artifacts[c] = f"disconnected(area={cl['area']:.3f},lcc={cl['lcc']},coh={cl['coh_frac']:.2f},nb_rel={cl['nb_rel']:.2f})"
                continue
            # Gate 3: Edge / interface rim artifact
            is_edge = (
                (cl["interior_frac"] < preset["min_interior_frac"])
                or (cl["iface_frac"] > preset["max_iface_frac"] and cl["interior_frac"] < 0.52 and cl["between_others"])
            )
            if is_edge:
                artifacts[c] = f"edge_rim(int={cl['interior_frac']:.2f},iface={cl['iface_frac']:.2f},btwn={cl['between_others']})"
                continue
            # Gate 4: Topography slope artifact (only when continuous/no bimodal valley OR thin high-slope rim)
            is_slope = (
                (cl["slope_high_auc"] > preset["max_slope_auc"] and cl["slope_keep"] < preset["min_slope_keep"] and cl["min_valley"] > 0.50)
                or (cl["slope_high_auc"] > preset["max_slope_auc"] and cl["interior_frac"] < 0.35)
            )
            if is_slope:
                artifacts[c] = f"slope_artifact(auc={cl['slope_high_auc']:.2f},keep={cl['slope_keep']:.2f},val={cl['min_valley']:.2f})"
                continue
            bulk.append(c)

        # Reject candidate k if ANY cluster failed repeatability or connectedness (over-splitting noise!)
        if noise_fail or len(bulk) < 2:
            continue

        # Check pairwise mechanical separability + bimodality + non-drift among all verified bulk clusters
        pair_ok = True
        for ii in range(len(bulk)):
            for jj in range(ii + 1, len(bulk)):
                a, b = min(bulk[ii], bulk[jj]), max(bulk[ii], bulk[jj])
                pm = ev["pairwise"][(a, b)]
                # Pure smooth scan-line drift check
                is_drift = (pm["row_r2_proj"] > preset["max_row_r2_drift"] and
                            (pm["valley_ratio"] > 0.45 or pm["detrended_d"] < preset["min_detrended_d"]))
                # Unimodal continuous distribution cut check (prevents slicing smooth hills/noise into contour bands!)
                is_unimodal_cut = (pm["valley_ratio"] > preset["max_valley"])
                # Hard floor on mechanical separation
                too_close = (pm["cohen_d"] < preset["min_cohen_d"])
                if is_drift or is_unimodal_cut or too_close:
                    pair_ok = False
                    break
            if not pair_ok:
                break

        if not pair_ok:
            continue

        n_ver = len(bulk)
        score = n_ver * 10.0 - len(artifacts) * 0.5 + ev["pass_ari"]
        if n_ver > best_k_ver or (n_ver == best_k_ver and score > best_score):
            best_k_ver = n_ver
            best_cand = ev
            best_bulk = bulk
            best_art = artifacts
            best_score = score

    if best_cand is None:
        return 1, 1, [0], {}, "no_verified_multimaterial_split"
    return best_k_ver, best_cand["k"], best_bulk, best_art, "verified"


def _build_full_map_and_uncertainty(P, k_ver, cand_k, bulk_cids, r_pass_ch, cand_ev=None):
    """Fit final segmentation on full (ny, nx) grid and compute boundary uncertainty map U in [0, 1]."""
    ny, nx = P["ny"], P["nx"]
    valid = P["full_valid"]
    Z_full_w, _, _ = _weighted_subspace(P["full_Za_sm"], r_pass_ch)

    if k_ver <= 1:
        labels = np.where(valid, 0, -1)
        unc = np.zeros((ny, nx), dtype=np.float64)
        return labels, unc

    # Fit GMM with cand_k on full grid; if cand_k > k_ver (artifact clusters were pruned),
    # map artifact pixels to their highest-posterior verified bulk component!
    lab_raw, probs_raw, gmm_full = _fit_gmm_grid(Z_full_w, valid, cand_k, seed=0)

    if cand_k == k_ver:
        labels = lab_raw
        probs = probs_raw
    else:
        # Match full-grid components to Pass A components so we know which are bulk vs artifacts
        if P["pass_mode"] == "evenodd":
            la_sub = lab_raw[0:(ny // 2) * 2:2]
            ref_m = P["valid_a"]
        else:
            la_sub = lab_raw
            ref_m = P["valid_a"]
        # Align cand_ev["la"] to full lab_raw
        _, _, _, _ = match_labels(cand_ev["la"], la_sub, valid_mask=ref_m)
        # Direct overlap matrix to identify which full components correspond to bulk_cids
        cm = np.zeros((cand_k, cand_k), dtype=np.int64)
        a_v = cand_ev["la"][ref_m]
        b_v = la_sub[ref_m]
        for i in range(cand_k):
            for j in range(cand_k):
                cm[i, j] = int(np.sum((a_v == i) & (b_v == j)))
        ri, ci = linear_sum_assignment(-cm)
        a_to_full = {int(i): int(j) for i, j in zip(ri, ci)}
        full_bulk = [a_to_full[c] for c in bulk_cids if c in a_to_full]
        if len(full_bulk) < k_ver:
            # Fallback: just fit k_ver directly
            labels, probs, _ = _fit_gmm_grid(Z_full_w, valid, k_ver, seed=0)
        else:
            p_sub = probs_raw[:, :, full_bulk]
            p_sum = np.maximum(p_sub.sum(axis=2, keepdims=True), 1e-12)
            probs = p_sub / p_sum
            labels = np.full((ny, nx), -1, dtype=int)
            labels[valid] = np.argmax(probs[valid], axis=1)

    # Canonical ordering: sort labels by descending pixel area (0 = largest material)
    counts = [(int((labels == c).sum()), c) for c in range(k_ver)]
    order = [c for _, c in sorted(counts, reverse=True)]
    remap = np.full_like(labels, -1)
    probs_ord = np.zeros_like(probs)
    for new_i, old_c in enumerate(order):
        remap[labels == old_c] = new_i
        probs_ord[:, :, new_i] = probs[:, :, old_c]
    labels = remap
    probs = probs_ord

    # Boundary uncertainty map U in [0, 1]:
    # (1) Normalized GMM posterior entropy
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(probs > 1e-12, probs * np.log(np.maximum(probs, 1e-12)), 0.0), axis=2)
    ent_norm = np.clip(ent / np.log(max(k_ver, 2)), 0.0, 1.0)

    # (2) Local 3x3 spatial boundary disagreement fraction
    neigh_dis = np.zeros((ny, nx), dtype=np.float64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            sh = np.roll(np.roll(labels, dy, axis=0), dx, axis=1)
            neigh_dis += (sh != labels).astype(np.float64)
    neigh_dis = neigh_dis / 8.0

    # (3) Cross-pass disagreement indicator (when full-res Pass A & Pass B exist)
    if cand_ev is not None and P["pass_mode"] != "evenodd" and cand_ev["la"].shape == (ny, nx):
        pass_dis = (cand_ev["la"] != cand_ev["lb_m"]).astype(np.float64)
        unc = 0.40 * ent_norm + 0.35 * pass_dis + 0.25 * neigh_dis
    else:
        unc = 0.55 * ent_norm + 0.45 * neigh_dis

    unc = np.where(valid, np.clip(unc, 0.0, 1.0), 0.0)
    return labels, unc


def run_vpr(P, k_max=6):
    """Run our Verified Physical Regions (VPR) rule on prepared map P."""
    r_pass = P["r_pass_ch"]
    Za_w, keep_ch, _ = _weighted_subspace(P["Za_sm"], r_pass)
    Zb_w, _, _ = _weighted_subspace(P["Zb_sm"], r_pass)
    Z_unsm_w, _, _ = _weighted_subspace(P["Za_unsm"], r_pass)
    Za_slcorr_w, _, _ = _weighted_subspace(P["Za_slcorr"], r_pass)

    cand_evals = []
    if (P["r_spatial_top3"] >= VPR_PRESETS["lenient"]["min_r_spatial"]
            and P["r_pass_top3"] >= VPR_PRESETS["lenient"]["min_r_pass"]):
        for k in range(2, k_max + 1):
            cand_evals.append(_evaluate_candidate_k(P, k, Za_w, Zb_w, Z_unsm_w, Za_slcorr_w, seed=0))

    decisions = {}
    for pname, preset in VPR_PRESETS.items():
        k_v, ck, bulk, art, reason = _decide_with_preset(P, cand_evals, preset)
        decisions[pname] = dict(k=k_v, cand_k=ck, bulk=bulk, artifacts=art, reason=reason)

    nom = decisions["nominal"]
    k_est = int(nom["k"])
    k_low = int(min(decisions["strict"]["k"], k_est))
    k_high = int(max(k_est, decisions["lenient"]["k"]))

    # Determine confidence status
    if P["r_spatial_top3"] < VPR_PRESETS["nominal"]["min_r_spatial"]:
        status = "spatially_incoherent"
    elif k_low == k_high:
        status = "confident"
    else:
        status = "not_sure"

    cand_ev = next((e for e in cand_evals if e["k"] == nom["cand_k"]), None)
    labels, uncertainty = _build_full_map_and_uncertainty(
        P, k_est, nom["cand_k"], nom["bulk"], r_pass, cand_ev=cand_ev
    )

    # Compute repeatability ARI of the final verified segmentation between Pass A and aligned Pass B
    if k_est >= 2 and cand_ev is not None:
        vov = P["valid_ov"]
        # Re-map artifact clusters on Pass A and Pass B for fair verified pass ARI
        if nom["cand_k"] == k_est:
            ver_pass_ari = float(adjusted_rand_score(cand_ev["la"][vov], cand_ev["lb_m"][vov]))
        else:
            # Map artifact clusters to nearest bulk component in Pass A & B
            bulk_idx = nom["bulk"]
            pa = cand_ev["probs_a"][:, :, bulk_idx].argmax(axis=2)
            # Match lb_m similarly using Pass B bulk labels where possible
            ver_pass_ari = float(adjusted_rand_score(pa[vov], cand_ev["lb_m"][vov]))
    else:
        ver_pass_ari = np.nan

    # Area fractions of final regions
    valid = P["full_valid"]
    area_fracs = [float((labels[valid] == c).mean()) for c in range(k_est)] if valid.any() else [1.0]

    # Per-region physical summary (adhesion, stiffness, work, dissipation, ringing)
    region_stats = []
    for c in range(k_est):
        mc = (labels == c)
        if mc.any():
            region_stats.append(dict(
                region=c,
                area_frac=float(mc.sum() / max(valid.sum(), 1)),
                adhesion_med=float(np.median(P["full_X_raw"][:, :, 0][mc])),
                stiffness_med=float(np.median(P["full_X_raw"][:, :, 1][mc])),
                work_med=float(np.median(P["full_X_raw"][:, :, 3][mc])),
                dissipation_med=float(np.median(P["full_X_raw"][:, :, 4][mc])),
                ringing_med=float(np.median(P["full_X_raw"][:, :, 5][mc])),
            ))

    return dict(
        k=k_est,
        k_low=k_low,
        k_high=k_high,
        status=status,
        cand_k=int(nom["cand_k"]),
        artifacts=nom["artifacts"],
        reason=nom["reason"],
        decisions=decisions,
        ver_pass_ari=ver_pass_ari,
        labels=labels,
        uncertainty=uncertainty,
        area_fracs=area_fracs,
        region_stats=region_stats,
        keep_channels=[P["feature_names"][i] for i in keep_ch],
        cand_summary=[
            dict(
                k=e["k"], pass_ari=round(e["pass_ari"], 3),
                min_dice=round(min(cl["dice"] for cl in e["clusters"]), 3),
                min_int=round(min(cl["interior_frac"] for cl in e["clusters"]), 3),
                min_nb_rel=round(min(cl["nb_rel"] for cl in e["clusters"]), 3),
                areas=[round(cl["area"], 3) for cl in e["clusters"]],
                max_sl_auc=round(max(cl["slope_high_auc"] for cl in e["clusters"]), 3),
                min_d=round(min(pm["cohen_d"] for pm in e["pairwise"].values()), 2),
                max_row_r2=round(max(pm["row_r2_proj"] for pm in e["pairwise"].values()), 2),
                max_valley=round(max(pm["valley_ratio"] for pm in e["pairwise"].values()), 2),
            )
            for e in cand_evals
        ],
    )

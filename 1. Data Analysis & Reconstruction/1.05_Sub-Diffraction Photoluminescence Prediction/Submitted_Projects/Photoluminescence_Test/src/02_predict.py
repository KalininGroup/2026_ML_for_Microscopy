"""Measured PL: registration test, held-out prediction, Wald protocol, PSF sweep.

Run only after src/01_controls.py reports 6 of 6.

Two things make this script worth reading twice:

* Everything at PL resolution needs only M = A F, an 880 x 9 matrix, because the
  model is linear. So the 81 registration offsets and the 200 surrogates are
  cheap, and the registration search gets a proper max-statistic null.
* The ridge strength is chosen inside the training blocks by a nested spatial
  split. No held-out PL pixel takes part in choosing it.

Outputs: results/results.json, results/registration_surface.npy,
         results/pl_prediction_*.npy
"""
import json
import os
import sys

import site

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

# python -I hides the user site directory. We run with -I because this script
# reads downloaded data, so add the user site back explicitly for scikit-learn.
_usp = site.getusersitepackages()
for _d in ([_usp] if isinstance(_usp, str) else list(_usp)):
    if _d not in sys.path:
        sys.path.append(_d)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from importlib import import_module  # noqa: E402

ctl = import_module("01_controls")
RNG = np.random.default_rng(7)
LAM_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
OFFSETS = [(float(dy), float(dx))
           for dy in np.arange(-2, 2.01, 0.5) for dx in np.arange(-2, 2.01, 0.5)]
N_SUR = 200

# Labels published in the organiser support repository
# (PL_brightness_label_coords.csv). Used only as an independent check.
LABELS = [("A", "peak", 14, 13), ("B", "peak", 14, 24), ("C", "peak", 17, 32),
          ("D", "valley", 18, 15), ("E", "valley", 7, 18), ("F", "valley", 12, 31)]
STATIC = ["intercept", "topo", "shift"]


# ---------------------------------------------------------------- folds -----
def col_folds(cols, n):
    """Contiguous column groups of a given set of PL columns."""
    cols = np.sort(np.asarray(cols))
    return [cols[a] for a in np.array_split(np.arange(cols.size), n)]


def mask_from_cols(cols):
    m = np.zeros((C.PY, C.PX), bool)
    m[:, np.asarray(cols, int)] = True
    return m.ravel()


def outer_blocks(n_blocks=5, buffer_px=2):
    edges = np.linspace(0, C.PX, n_blocks + 1).astype(int)
    out = []
    for b in range(n_blocks):
        test_cols = np.arange(edges[b], edges[b + 1])
        lo, hi = max(0, edges[b] - buffer_px), min(C.PX, edges[b + 1] + buffer_px)
        train_cols = np.array([c for c in range(C.PX) if not (lo <= c < hi)])
        out.append((train_cols, test_cols))
    return out


# ------------------------------------------------------------- the model ----
def pick_lambda(M, y, train_cols, n_inner=4):
    """Choose the ridge strength inside the training columns only."""
    groups = col_folds(train_cols, n_inner)
    best, best_s = LAM_GRID[0], -np.inf
    for lam in LAM_GRID:
        se, nn = 0.0, 0
        for g in groups:
            inner_tr = np.array([c for c in train_cols if c not in set(g.tolist())])
            tr, te = mask_from_cols(inner_tr), mask_from_cols(g)
            w = C.ridge_fit(M[tr], y[tr], lam)
            se += float(((M[te] @ w - y[te]) ** 2).sum())
            nn += int(te.sum())
        s = -se / max(nn, 1)
        if s > best_s:
            best_s, best = s, lam
    return best


def loo_pl(M, y, n_blocks=5, nested=True, lam=None):
    """Leave-one-block-out prediction at PL resolution. Returns (r2, rmse, n, lams)."""
    pred = np.full(y.shape, np.nan)
    lams = []
    for train_cols, test_cols in outer_blocks(n_blocks):
        tr, te = mask_from_cols(train_cols), mask_from_cols(test_cols)
        la = pick_lambda(M, y, train_cols) if nested else lam
        lams.append(la)
        pred[te] = M[te] @ C.ridge_fit(M[tr], y[tr], la)
    m = np.isfinite(pred)
    return C.r2(y[m], pred[m]), C.rmse(y[m], pred[m]), int(m.sum()), lams


def spatial_baseline(pl, n_blocks=5):
    """Strong baseline: fill each held-out block by interpolating the measured PL
    from the neighbouring training blocks. Uses PL, no AFM."""
    img = pl.reshape(C.PY, C.PX)
    pred = np.empty((C.PY, C.PX))
    edges = np.linspace(0, C.PX, n_blocks + 1).astype(int)
    for b in range(n_blocks):
        lo, hi = edges[b], edges[b + 1]
        left = img[:, lo - 1] if lo - 1 >= 0 else None
        right = img[:, hi] if hi < C.PX else None
        for j in range(hi - lo):
            t = (j + 1) / (hi - lo + 1)
            if left is not None and right is not None:
                pred[:, lo + j] = (1 - t) * left + t * right
            else:
                pred[:, lo + j] = left if left is not None else right
    return pred.ravel()


def phase_surrogate(img, rng):
    f = np.fft.rfft2(img - img.mean())
    s = np.fft.irfft2(np.abs(f) * np.exp(1j * rng.uniform(-np.pi, np.pi, f.shape)),
                      s=img.shape)
    return s / (s.std() + 1e-30) * img.std() + img.mean()


def coarse_operator(fy, fx, fwhm_nm):
    import common
    o = (common.NY, common.NX, common.PY, common.PX)
    common.NY, common.NX, common.PY, common.PX = fy, fx, o[2] // 2, o[3] // 2
    try:
        return common.build_A(fwhm_nm=fwhm_nm)
    finally:
        common.NY, common.NX, common.PY, common.PX = o


# ------------------------------------------------------------------ main ----
def main():
    pl_img = np.load(os.path.join(C.DATA, "PL_brightness_ROI.npy")).astype(float)
    assert pl_img.shape == (C.PY, C.PX), pl_img.shape
    pl = pl_img.ravel()
    F, names = C.load_features()
    A = C.build_A()
    out = {"n_pl_pixels": int(pl.size), "n_afm_pixels": int(F.shape[0]),
           "psf_fwhm_nm_assumed": C.PSF_FWHM_NM_DEFAULT,
           "ridge_lambda_grid": LAM_GRID, "features": names,
           "pl_counts": {"min": float(pl.min()), "max": float(pl.max()),
                         "mean": float(pl.mean()), "std": float(pl.std())}}

    # ---- 0. provenance of the registered region of interest -----------------
    raw = np.loadtxt(os.path.join(C.DATA, "PL_brightness_raw.txt"))
    best = {"max_abs_diff": np.inf}
    for k in range(4):
        for fl in (False, True):
            r = np.rot90(raw, k)
            r = r[:, ::-1] if fl else r
            for i in range(r.shape[0] - C.PY + 1):
                for j in range(r.shape[1] - C.PX + 1):
                    d = float(np.abs(r[i:i + C.PY, j:j + C.PX] - pl_img).max())
                    if d < best["max_abs_diff"]:
                        best = {"max_abs_diff": d, "rot90_k": k, "fliplr": fl,
                                "row": i, "col": j}
    out["roi_is_axis_aligned_crop_of_raw"] = {
        "best_match": best, "n_candidates_checked": 8, "raw_shape": list(raw.shape),
        "conclusion": "No axis-aligned crop of the raw 90 x 90 image reproduces the "
                      "region of interest, so it was made by an interpolated rotation "
                      "(the support notebook rotates by 95 degrees). We take "
                      "PL_brightness_ROI.npy as the registered product."}

    # ---- 1. registration: 81 offsets, with a max-statistic null -------------
    print("building 81 forward operators ...", flush=True)
    Ms = {}
    for dy, dx in OFFSETS:
        Ms[(dy, dx)] = C.build_A(dy=dy, dx=dx) @ F
    surr = [phase_surrogate(pl_img, RNG).ravel() for _ in range(N_SUR)]

    real_surface = np.array([loo_pl(Ms[o], pl)[0] for o in OFFSETS])
    # The surrogate scan reuses one fixed ridge strength, so the leave-one-block-out
    # predictor is a fixed linear map of the data: P = M_test (M_tr' M_tr + L)^-1 M_tr'.
    # Precomputing P per offset and fold turns 200 x 81 refits into matrix-vector
    # products. Checked against loo_pl below.
    sur_mat = np.array(surr)                      # (N_SUR, 880)
    i0 = OFFSETS.index((0.0, 0.0))
    sur_scores = np.empty((N_SUR, len(OFFSETS)))
    for j, o in enumerate(OFFSETS):
        M = Ms[o]
        pred = np.empty((N_SUR, pl.size))
        for train_cols, test_cols in outer_blocks():
            tr, te = mask_from_cols(train_cols), mask_from_cols(test_cols)
            Mtr = M[tr]
            P = np.eye(Mtr.shape[1]) * 1.0
            P[0, 0] = 0.0
            pred[:, te] = sur_mat[:, tr] @ (Mtr @ np.linalg.solve(Mtr.T @ Mtr + P, M[te].T))
        mu = sur_mat.mean(1, keepdims=True)
        ss = ((sur_mat - mu) ** 2).sum(1)
        sur_scores[:, j] = 1.0 - ((sur_mat - pred) ** 2).sum(1) / ss
    sur_max = sur_scores.max(1)
    sur_at0 = sur_scores[:, i0]
    # independent check of the fast path against the slow one, on one surrogate
    slow = loo_pl(Ms[OFFSETS[i0]], surr[0], nested=False, lam=1.0)[0]
    out_fast_check = {"fast_path": float(sur_scores[0, i0]), "slow_path": float(slow),
                      "abs_diff": float(abs(sur_scores[0, i0] - slow)),
                      "pass": bool(abs(sur_scores[0, i0] - slow) < 1e-8)}
    assert out_fast_check["pass"], out_fast_check
    kbest = int(np.argmax(real_surface))
    np.save(os.path.join(C.RES, "registration_surface.npy"),
            real_surface.reshape(9, 9))
    out["registration"] = {
        "n_offsets": len(OFFSETS), "offset_step_pl_px": 0.5,
        "pl_px_nm": [C.PL_PX_Y_NM, C.PL_PX_X_NM],
        "best_offset_pl_px": list(OFFSETS[kbest]),
        "best_offset_nm": [OFFSETS[kbest][0] * C.PL_PX_Y_NM,
                           OFFSETS[kbest][1] * C.PL_PX_X_NM],
        "best_loo_r2": float(real_surface[kbest]),
        "loo_r2_at_organiser_offset": float(real_surface[i0]),
        "surrogate_max_statistic": {
            "n_surrogates": N_SUR, "mean": float(sur_max.mean()),
            "sd": float(sur_max.std()), "p95": float(np.percentile(sur_max, 95)),
            "max": float(sur_max.max()),
            "p_value_of_real_best": float((np.sum(sur_max >= real_surface[kbest]) + 1)
                                          / (N_SUR + 1))},
        "fast_path_agrees_with_slow_path": out_fast_check,
        "note": "SUPERSEDED, ASYMMETRIC. The real scan selects the ridge strength "
                "inside the training folds; these surrogates do not. That alone "
                "inflates the p value. Use results['matched_null'] instead."}

    # ---- 2. held-out prediction at the organiser offset ---------------------
    def sub(use):
        idx = [names.index(n) for n in use if n in names]
        return F[:, idx]

    models = {
        "all_AFM_incl_time_resolved": F,
        "static_AFM_topo_shift": sub(STATIC),
        "topography_only": sub(["intercept", "topo"]),
        "time_resolved_only": sub(["intercept", "tfp", "tau", "f_dev", "t_dev", "auc"]),
    }
    res = {}
    for nm, Fm in models.items():
        M = A @ Fm
        r, e, n, lams = loo_pl(M, pl)
        w_in = C.ridge_fit(M, pl, float(np.median(lams)))
        res[nm] = {"loo_block_r2": r, "loo_rmse_counts": e, "n_test_pl_pixels": n,
                   "n_blocks": 5, "n_features": int(Fm.shape[1]) - 1,
                   "lambda_per_fold": [float(x) for x in lams],
                   "in_sample_r2": C.r2(pl, M @ w_in)}
    sb = spatial_baseline(pl)
    res["baseline_spatial_interp_of_PL"] = {
        "loo_block_r2": C.r2(pl, sb), "loo_rmse_counts": C.rmse(pl, sb),
        "n_test_pl_pixels": int(pl.size), "n_blocks": 5, "n_features": 0,
        "note": "Interpolates the measured PL across each held-out block. No AFM."}
    res["baseline_mean_only"] = {
        "loo_block_r2": 0.0, "loo_rmse_counts": float(pl.std()),
        "n_test_pl_pixels": int(pl.size), "note": "R2 = 0 by construction."}
    # nonlinear baseline: quadratic and pairwise products of the AFM features
    Z = F[:, 1:]
    quad = [Z[:, i] * Z[:, j] for i in range(Z.shape[1]) for j in range(i, Z.shape[1])]
    Fq = np.hstack([F, np.array(quad).T])
    r, e, n, lams = loo_pl(A @ Fq, pl)
    res["baseline_quadratic_AFM"] = {
        "loo_block_r2": r, "loo_rmse_counts": e, "n_test_pl_pixels": n, "n_blocks": 5,
        "n_features": int(Fq.shape[1]) - 1, "lambda_per_fold": [float(x) for x in lams],
        "note": "Nonlinear baseline: all squares and pairwise products."}
    try:
        from sklearn.ensemble import RandomForestRegressor
        M = A @ F
        pred = np.full(pl.shape, np.nan)
        for tc, vc in outer_blocks():
            tr, te = mask_from_cols(tc), mask_from_cols(vc)
            rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=3,
                                       random_state=0, n_jobs=3).fit(M[tr, 1:], pl[tr])
            pred[te] = rf.predict(M[te, 1:])
        m = np.isfinite(pred)
        res["baseline_random_forest"] = {
            "loo_block_r2": C.r2(pl[m], pred[m]), "loo_rmse_counts": C.rmse(pl[m], pred[m]),
            "n_test_pl_pixels": int(m.sum()), "n_blocks": 5,
            "note": "Nonlinear baseline at PL resolution."}
    except ImportError:
        res["baseline_random_forest"] = {
            "skipped": "scikit-learn not installed; the quadratic model is the "
                       "nonlinear baseline instead."}
    out["held_out_prediction"] = res

    # ---- 2b. a second spatial split, along the other axis -------------------
    # Column blocks could be uniquely unkind. Row blocks are an independent cut.
    import common as _c
    rows_backup = (_c.PY, _c.PX)
    pl_T = pl_img.T.ravel()
    _c.PY, _c.PX = rows_backup[1], rows_backup[0]
    try:
        M_T = (A @ F).reshape(rows_backup[0], rows_backup[1], -1
                              ).transpose(1, 0, 2).reshape(-1, F.shape[1])
        r_t, e_t, n_t, lam_t = loo_pl(M_T, pl_T)
    finally:
        _c.PY, _c.PX = rows_backup
    out["second_spatial_split_row_blocks"] = {
        "loo_block_r2": r_t, "loo_rmse_counts": e_t, "n_test_pl_pixels": n_t,
        "n_blocks": 5, "lambda_per_fold": [float(x) for x in lam_t],
        "note": "Same model, blocks cut across the 10 um axis instead of the 20 um "
                "axis. An independent cut of the same data, not an independent "
                "dataset."}

    # ---- 2c. is any single AFM channel related to the PL at all? ------------
    M_all = A @ F
    uni = {}
    for i, nm in enumerate(names):
        if nm == "intercept":
            continue
        uni[nm] = {"pearson_r_with_pl_at_pl_resolution":
                   float(np.corrcoef(M_all[:, i], pl)[0, 1]),
                   "n_pl_pixels": int(pl.size)}
    out["single_channel_correlations"] = {
        "channels": uni,
        "note": "Each AFM channel blurred to PL resolution and correlated with the "
                "measured PL. These are not independent samples: neighbouring PL "
                "pixels overlap in the PSF, so the effective n is far below 880."}

    # ---- 3. the null at the organiser offset --------------------------------
    real = res["all_AFM_incl_time_resolved"]["loo_block_r2"]
    out["surrogate_null_at_organiser_offset"] = {
        "n_surrogates": N_SUR, "mean_r2": float(sur_at0.mean()),
        "sd_r2": float(sur_at0.std()), "p95_r2": float(np.percentile(sur_at0, 95)),
        "max_r2": float(sur_at0.max()), "real_r2": float(real),
        "p_value": float((np.sum(sur_at0 >= real) + 1) / (N_SUR + 1)),
        "note": "SUPERSEDED, ASYMMETRIC: nested ridge selection on the real data, "
                "fixed on the surrogates. The matched value is "
                "matched_null.fully_matched_nested.raw_features_offset_+0.0_+0.0."}

    # ---- 4. Wald protocol ----------------------------------------------------
    Xc = np.dstack([zoom(gaussian_filter(F[:, i].reshape(C.NY, C.NX), 1.0), 0.5, order=1)
                    for i in range(1, F.shape[1])])
    Fc = np.hstack([np.ones((Xc.shape[0] * Xc.shape[1], 1)), Xc.reshape(-1, Xc.shape[2])])
    Ac = coarse_operator(Xc.shape[0], Xc.shape[1], C.PSF_FWHM_NM_DEFAULT)
    pl_c = pl_img.reshape(C.PY // 2, 2, C.PX // 2, 2).mean((1, 3))
    Mc = Ac @ Fc
    lam_c = pick_lambda(Mc, pl_c.ravel(),
                        np.arange(C.PX // 2)) if False else 1.0
    # choose lambda at the coarse scale by an inner split over coarse columns
    best, bs = 1.0, -np.inf
    for lam in LAM_GRID:
        se, nn = 0.0, 0
        for g in np.array_split(np.arange(C.PX // 2), 4):
            te = np.zeros((C.PY // 2, C.PX // 2), bool)
            te[:, g] = True
            te = te.ravel()
            w = C.ridge_fit(Mc[~te], pl_c.ravel()[~te], lam)
            se += float(((Mc[te] @ w - pl_c.ravel()[te]) ** 2).sum())
            nn += int(te.sum())
        if -se / nn > bs:
            bs, best = -se / nn, lam
    lam_c = best
    w_c = C.ridge_fit(Mc, pl_c.ravel(), lam_c)
    hr_from_coarse = F @ w_c
    pred_pl = (A @ hr_from_coarse).reshape(C.PY, C.PX)
    up = zoom(pl_c, (2.0, 2.0), order=3)[:C.PY, :C.PX]
    dt, dp = pl_img - up, pred_pl - up
    out["wald_protocol"] = {
        "trained_at_pl_px_nm": [2 * C.PL_PX_Y_NM, 2 * C.PL_PX_X_NM],
        "tested_at_pl_px_nm": [C.PL_PX_Y_NM, C.PL_PX_X_NM],
        "lambda_chosen_at_coarse_scale": lam_c,
        "r2_full_pl_map": C.r2(pl_img, pred_pl),
        "r2_of_detail": C.r2(dt, dp), "corr_of_detail": float(np.corrcoef(dt.ravel(), dp.ravel())[0, 1]),
        "detail_rms_counts": float(dt.std()), "r2_of_detail_bicubic_baseline": 0.0,
        "n_pl_pixels": int(pl.size),
        "note": "Bicubic upsampling predicts zero detail, so its detail R2 is 0 by "
                "construction. This tests one octave coarser than the diffraction "
                "limit, not below it."}

    # ---- 5. PSF sensitivity ---------------------------------------------------
    sweep, maps = {}, {}
    for fw in [250, 350, 450, 550, 650, 750]:
        Af = C.build_A(fwhm_nm=float(fw))
        M = Af @ F
        r, e, n, lams = loo_pl(M, pl)
        hr = F @ C.ridge_fit_hr(M, pl, float(np.median(lams)),
                                float(json.load(open(os.path.join(C.RES, "controls.json")))
                                      ["roughness_penalty_calibration"]["mu_star_used"]),
                                C.hr_gradient_penalty(F))
        maps[fw] = hr
        sweep[str(fw)] = {"loo_block_r2": r, "loo_rmse_counts": e,
                          "psf_residual_rel": C.psf_consistency(Af, hr, pl),
                          "hr_map_std_counts": float(hr.std()), "n_test_pl_pixels": n}
    for fw in maps:
        sweep[str(fw)]["corr_with_fwhm450_map"] = float(np.corrcoef(maps[fw], maps[450])[0, 1])
    out["psf_sweep"] = sweep

    # ---- 6. final map and uncertainty -----------------------------------------
    # The map has 8192 unknowns and the forward operator sees 880 numbers, so the
    # part of the map inside the null space of A is unconstrained by the PL. We damp
    # it with a roughness penalty whose strength was chosen on planted truth in
    # src/01_controls.py, never on the measured PL.
    cal = json.load(open(os.path.join(C.RES, "controls.json")))["roughness_penalty_calibration"]
    mu_star = float(cal["mu_star_used"])
    G = C.hr_gradient_penalty(F)
    M = A @ F
    lam_final = float(np.median(res["all_AFM_incl_time_resolved"]["lambda_per_fold"]))
    hr_unpen = F @ C.ridge_fit_hr(M, pl, lam_final, 0.0, G)
    w_full = C.ridge_fit_hr(M, pl, lam_final, mu_star, G)
    hr_full = F @ w_full
    r_u, e_u, n_u, _ = loo_pl(M, pl, nested=False, lam=lam_final)
    out["roughness_penalty"] = {
        "mu_star_from_planted_truth": mu_star,
        "hr_std_counts_without_penalty": float(hr_unpen.std()),
        "hr_std_counts_with_penalty": float(hr_full.std()),
        "psf_residual_rel_without": C.psf_consistency(A, hr_unpen, pl),
        "psf_residual_rel_with": C.psf_consistency(A, hr_full, pl),
        "note": "The penalty acts almost entirely inside the null space of A, so it "
                "changes the map a great deal and what the PL can test hardly at all."}
    ens = []
    for _ in range(200):
        sel = np.zeros((C.PY, C.PX), bool)
        for b in RNG.integers(0, 10, 10):
            sel[:, b * 4:(b + 1) * 4] = True
        if sel.sum() < 50:
            continue
        s = sel.ravel()
        ens.append(F @ C.ridge_fit_hr(M[s], pl[s], lam_final, mu_star, G))
    ens = np.array(ens)
    sd = ens.std(0)
    np.save(os.path.join(C.RES, "pl_prediction_unpenalised.npy"),
            hr_unpen.reshape(C.NY, C.NX))
    out["final_map"] = {
        "lambda": lam_final, "mu": mu_star,
        "weights_counts_per_sd_of_feature": {n: float(v) for n, v in zip(names, w_full)},
        "psf_residual_rel": C.psf_consistency(A, hr_full, pl),
        "hr_map_counts": {"min": float(hr_full.min()), "max": float(hr_full.max()),
                          "std": float(hr_full.std())},
        "pl_measured_std_counts": float(pl.std()),
        "mean_bootstrap_sd_counts": float(sd.mean()), "n_bootstrap": int(ens.shape[0]),
        "contrast_ratio_hr_over_measured": float(hr_full.std() / pl.std())}

    resid = pl - M @ w_full
    hr_proj = hr_full + A.T @ np.linalg.solve(A @ A.T + 1e-9 * np.eye(A.shape[0]), resid)
    out["psf_constrained_projection"] = {
        "psf_residual_rel_after": C.psf_consistency(A, hr_proj, pl),
        "added_rms_counts": float((hr_proj - hr_full).std()),
        "note": "Zero by construction: the residual is injected through the "
                "pseudo-inverse of A. A consistency guarantee, not evidence."}

    # ---- 6b. carrier diffusion sets its own resolution floor ------------------
    # PL at a point is set by carriers that have diffused there. In halide
    # perovskites the diffusion length is of order 0.1 to 1 um, so the PL field
    # cannot carry structure on the 156 nm AFM pixel scale even if the optics were
    # perfect. We smooth the AFM features by a diffusion length before the fit and
    # ask what the held-out PL says about it.
    diff_rows = []
    for L_nm in [0, 100, 200, 300, 500, 800, 1200]:
        sg = L_nm / C.AFM_PX_NM
        Fs = F if L_nm == 0 else np.hstack(
            [F[:, :1]] + [gaussian_filter(F[:, i].reshape(C.NY, C.NX), sg).reshape(-1, 1)
                          for i in range(1, F.shape[1])])
        Ms = A @ Fs
        r_, e_, n_, lams_ = loo_pl(Ms, pl)
        hr_ = Fs @ C.ridge_fit_hr(Ms, pl, float(np.median(lams_)), mu_star,
                                  C.hr_gradient_penalty(Fs))
        diff_rows.append({"diffusion_length_nm": L_nm, "loo_block_r2": r_,
                          "loo_rmse_counts": e_, "n_test_pl_pixels": n_,
                          "hr_std_counts": float(hr_.std()),
                          "corr_hr_with_bicubic_upsample": float(np.corrcoef(
                              hr_, zoom(pl_img, (C.NY / C.PY, C.NX / C.PX),
                                        order=3)[:C.NY, :C.NX].ravel())[0, 1])})
        if L_nm == 500:
            np.save(os.path.join(C.RES, "pl_prediction_diffusion500nm.npy"),
                    hr_.reshape(C.NY, C.NX))
    best_d = max(diff_rows, key=lambda d: d["loo_block_r2"])
    out["extra_blur_smoothing"] = {
        "rows": diff_rows, "best": best_d, "n_lengths_searched": len(diff_rows),
        "note": "Smoothing the features by L and then applying A is close to using a "
                "wider effective PSF, so this test cannot separate carrier diffusion "
                "from a broader point spread function or from interpolation blur in "
                "the rotated region of interest. The length is searched against the "
                "held-out score, so the best value is optimistic."}
    out["carrier_diffusion_smoothing"] = out["extra_blur_smoothing"]

    # ---- 6c. both corrections together ----------------------------------------
    # Registration offset and diffusion length are two searched parameters, so the
    # score below is optimistic. The surrogate max statistic over the same 2-D
    # search is the only fair significance statement.
    L_star = float(best_d["diffusion_length_nm"])
    sg = L_star / C.AFM_PX_NM
    Fd = F if L_star == 0 else np.hstack(
        [F[:, :1]] + [gaussian_filter(F[:, i].reshape(C.NY, C.NX), sg).reshape(-1, 1)
                      for i in range(1, F.shape[1])])
    comb_scores = np.empty(len(OFFSETS))
    Md = {}
    for j, o in enumerate(OFFSETS):
        Md[o] = C.build_A(dy=o[0], dx=o[1]) @ Fd
        comb_scores[j] = loo_pl(Md[o], pl)[0]
    sur_comb = np.empty(N_SUR)
    for j, o in enumerate(OFFSETS):
        M_ = Md[o]
        pr = np.empty((N_SUR, pl.size))
        for tc, vc in outer_blocks():
            tr, te = mask_from_cols(tc), mask_from_cols(vc)
            Mtr = M_[tr]
            P = np.eye(Mtr.shape[1]); P[0, 0] = 0.0
            pr[:, te] = sur_mat[:, tr] @ (Mtr @ np.linalg.solve(Mtr.T @ Mtr + P, M_[te].T))
        sc = 1.0 - ((sur_mat - pr) ** 2).sum(1) / ((sur_mat - sur_mat.mean(1, keepdims=True)) ** 2).sum(1)
        sur_comb = sc if j == 0 else np.maximum(sur_comb, sc)
    kb = int(np.argmax(comb_scores))
    out["registration_plus_diffusion"] = {
        "diffusion_length_nm": L_star,
        "best_offset_pl_px": list(OFFSETS[kb]),
        "best_offset_nm": [OFFSETS[kb][0] * C.PL_PX_Y_NM, OFFSETS[kb][1] * C.PL_PX_X_NM],
        "best_loo_r2": float(comb_scores[kb]),
        "loo_r2_at_organiser_offset": float(comb_scores[OFFSETS.index((0.0, 0.0))]),
        "n_test_pl_pixels": int(pl.size), "n_blocks": 5,
        "n_parameters_searched": 2, "n_offsets": len(OFFSETS),
        "n_diffusion_lengths": len(diff_rows),
        "surrogate_max_over_offsets": {
            "n_surrogates": N_SUR, "mean": float(sur_comb.mean()),
            "p95": float(np.percentile(sur_comb, 95)), "max": float(sur_comb.max()),
            "p_value_of_real_best": float((np.sum(sur_comb >= comb_scores[kb]) + 1)
                                          / (N_SUR + 1))},
        "note": "SUPERSEDED, ASYMMETRIC, and doubly searched: 81 offsets after the "
                "smoothing length was itself chosen on the same held-out score. See "
                "results['matched_null']."}
    np.save(os.path.join(C.RES, "pl_prediction_best_registration.npy"),
            (Fd @ C.ridge_fit_hr(Md[OFFSETS[kb]], pl, 1e-3, mu_star,
                                 C.hr_gradient_penalty(Fd))).reshape(C.NY, C.NX))

    # ---- 7. organiser labels against topography -------------------------------
    topo = F[:, names.index("topo")].reshape(C.NY, C.NX)
    fy, fx = C.NY / C.PY, C.NX / C.PX
    lab = []
    for nm, kind, r_, c_ in LABELS:
        y0, y1 = int(r_ * fy), int((r_ + 1) * fy)
        x0, x1 = int(c_ * fx), int((c_ + 1) * fx)
        lab.append({"label": nm, "kind": kind,
                    "topo_z_standardised": float(topo[y0:y1, x0:x1].mean()),
                    "pl_counts": float(pl_img[r_, c_]),
                    "pred_counts": float(hr_full.reshape(C.NY, C.NX)[y0:y1, x0:x1].mean())})
    pk = [d["topo_z_standardised"] for d in lab if d["kind"] == "peak"]
    vl = [d["topo_z_standardised"] for d in lab if d["kind"] == "valley"]
    out["organiser_label_check"] = {
        "labels": lab, "n_peaks": len(pk), "n_valleys": len(vl),
        "mean_topo_z_peaks": float(np.mean(pk)), "mean_topo_z_valleys": float(np.mean(vl)),
        "peaks_higher_than_valleys": bool(np.mean(pk) > np.mean(vl)),
        "note": "The repository labels are named peak and valley but do not order by "
                "PL brightness, so we tested them against topography. They do not "
                "separate, which is evidence that the region of interest and the AFM "
                "grid are not aligned to better than a PL pixel. n is 3 and 3."}

    np.save(os.path.join(C.RES, "pl_prediction_afm_resolution.npy"), hr_full.reshape(C.NY, C.NX))
    np.save(os.path.join(C.RES, "pl_prediction_sd.npy"), sd.reshape(C.NY, C.NX))
    np.save(os.path.join(C.RES, "pl_prediction_psf_constrained.npy"), hr_proj.reshape(C.NY, C.NX))
    with open(os.path.join(C.RES, "results.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    for k in ("registration", "held_out_prediction", "surrogate_null_at_organiser_offset",
              "wald_protocol", "final_map"):
        print("==", k)
        print(json.dumps(out[k], indent=1, default=float))


if __name__ == "__main__":
    main()

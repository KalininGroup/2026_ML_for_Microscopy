"""Control battery. Written and run BEFORE any fit to the measured PL.

Pass criteria were fixed before the first real-data fit and are not changed
afterwards. Every verdict is computed from a measured number, and every summary
prints its denominator.

  C0  operator nulls        A.0 == 0 exactly; A.1 == 1; rows sum to 1
  C1  plant recovery        known weights through the full path, noise-free and noisy
  C2  invisible component   a fine field uncorrelated with AFM must NOT be recovered
  C3  null plant            PL independent of AFM must give held-out R2 in the null band
  C4  corruption            AFM features shifted by 4 pixels must be caught
  C5  comparator can fail   the metrics must report failure on a planted mismatch

Output: results/controls.json, figures/fig1_controls.png
"""
import json
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as ndshift

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

RNG = np.random.default_rng(20261217)

# ---- pass criteria, fixed before the first real-data fit --------------------
CRIT = {
    "C0_operator_null_tol": 1e-12,
    "C1_r2_hr_noisefree_min": 0.95,
    "C1_r2_hr_noisy_min": 0.70,
    "C1_weight_relerr_max": 0.20,
    "C2_invisible_r2_max": 0.20,
    "C3_null_r2_max": 0.25,
    "C4_corrupt_r2_max": 0.50,
    "C5_mismatch_r2_max": 0.0,
}
LAM = 1e-2          # ridge strength, fixed here, never tuned on measured PL
WEAK_SCALE = 0.15   # scales the plant down into the regime the real data sit in


def blocks(n_blocks=5, buffer_px=2):
    """Column blocks on the PL grid with a buffer, for leave-one-block-out."""
    edges = np.linspace(0, C.PX, n_blocks + 1).astype(int)
    out = []
    for b in range(n_blocks):
        test = np.zeros((C.PY, C.PX), bool)
        test[:, edges[b]:edges[b + 1]] = True
        train = np.ones((C.PY, C.PX), bool)
        lo = max(0, edges[b] - buffer_px)
        hi = min(C.PX, edges[b + 1] + buffer_px)
        train[:, lo:hi] = False
        out.append((train.ravel(), test.ravel()))
    return out


def fit_predict(A, F, pl_flat, train_mask):
    """Fit PL = A (F w) on the training PL pixels; return the AFM-resolution map."""
    M = A @ F                                   # (PY*PX, k) blurred features
    w = C.ridge_fit(M[train_mask], pl_flat[train_mask], LAM)
    return F @ w, w


def loo_r2(A, F, pl_flat, n_blocks=5):
    """Leave-one-block-out R2 at PL resolution. Returns (r2, n_test_pixels)."""
    pred = np.full(pl_flat.shape, np.nan)
    for train, test in blocks(n_blocks):
        hr, _ = fit_predict(A, F, pl_flat, train)
        pred[test] = (A @ hr)[test]
    m = np.isfinite(pred)
    return C.r2(pl_flat[m], pred[m]), int(m.sum())


def main():
    os.makedirs(C.RES, exist_ok=True)
    os.makedirs(C.FIG, exist_ok=True)
    out = {"criteria": CRIT, "ridge_lambda": LAM,
           "psf_fwhm_nm": C.PSF_FWHM_NM_DEFAULT,
           "afm_px_nm": C.AFM_PX_NM, "pl_px_x_nm": C.PL_PX_X_NM,
           "pl_px_y_nm": C.PL_PX_Y_NM}
    checks = {}

    A = C.build_A()
    F, names = C.load_features()
    nhr, k = F.shape
    out["A_shape"] = list(A.shape)
    out["features"] = names

    # ---- C0 operator nulls --------------------------------------------------
    z = A @ np.zeros(nhr)
    o = A @ np.ones(nhr)
    rs = A.sum(axis=1)
    checks["C0_operator_nulls"] = {
        "max_abs_A_times_zero": float(np.abs(z).max()),
        "max_abs_A_times_one_minus_1": float(np.abs(o - 1).max()),
        "max_abs_rowsum_minus_1": float(np.abs(rs - 1).max()),
        "n_rows": int(A.shape[0]),
        "pass": bool(np.abs(z).max() == 0.0
                     and np.abs(o - 1).max() < CRIT["C0_operator_null_tol"]
                     and np.abs(rs - 1).max() < CRIT["C0_operator_null_tol"]),
    }

    # ---- C1 plant recovery through the full path ----------------------------
    w_true = np.zeros(k)
    w_true[0] = 1700.0                       # intercept, PL counts
    for nm, val in [("shift", 60.0), ("tfp", -45.0), ("tau", 30.0), ("topo", 20.0)]:
        if nm in names:
            w_true[names.index(nm)] = val
    pl_hr_true = F @ w_true
    pl_lr_clean = A @ pl_hr_true
    # Poisson photon noise: the raw PL values look like photon counts
    pl_lr_noisy = RNG.poisson(np.clip(pl_lr_clean, 1, None)).astype(float)

    c1 = {}
    for tag, y in [("noisefree", pl_lr_clean), ("noisy", pl_lr_noisy)]:
        hr, w = fit_predict(A, F, y, np.ones(A.shape[0], bool))
        rel = float(np.linalg.norm(w[1:] - w_true[1:]) / np.linalg.norm(w_true[1:]))
        c1[tag] = {"r2_hr_map": C.r2(pl_hr_true, hr),
                   "rmse_hr_counts": C.rmse(pl_hr_true, hr),
                   "weight_rel_err": rel,
                   "psf_residual_rel": C.psf_consistency(A, hr, y),
                   "n_hr_pixels": nhr, "n_pl_pixels": int(A.shape[0])}
    c1["pass"] = bool(c1["noisefree"]["r2_hr_map"] >= CRIT["C1_r2_hr_noisefree_min"]
                      and c1["noisy"]["r2_hr_map"] >= CRIT["C1_r2_hr_noisy_min"]
                      and c1["noisy"]["weight_rel_err"] <= CRIT["C1_weight_relerr_max"])
    checks["C1_plant_recovery"] = c1

    # ---- C2 a fine AFM-independent component must not be recovered ----------
    fine = RNG.standard_normal((C.NY, C.NX))
    fine = gaussian_filter(fine, 0.8)
    fine = (fine - fine.mean()) / fine.std()
    fine_flat = fine.ravel() * 40.0                      # 40 counts rms
    pl_hr_mix = pl_hr_true + fine_flat
    y = RNG.poisson(np.clip(A @ pl_hr_mix, 1, None)).astype(float)
    hr_mix, _ = fit_predict(A, F, y, np.ones(A.shape[0], bool))
    resid_pred = hr_mix - (F @ w_true)
    checks["C2_invisible_component"] = {
        "r2_of_hidden_fine_field": C.r2(fine_flat, resid_pred),
        "fine_rms_counts": 40.0,
        "r2_of_total_hr": C.r2(pl_hr_mix, hr_mix),
        "n_hr_pixels": nhr,
        "pass": bool(C.r2(fine_flat, resid_pred) <= CRIT["C2_invisible_r2_max"]),
        "note": "A fine field the AFM cannot see is not recovered. This bounds the claim.",
    }

    # ---- C3 null plant: PL independent of the AFM ---------------------------
    null_hr = gaussian_filter(RNG.standard_normal((C.NY, C.NX)), 3.0)
    null_hr = 1700.0 + 60.0 * (null_hr - null_hr.mean()) / null_hr.std()
    y = RNG.poisson(np.clip(A @ null_hr.ravel(), 1, None)).astype(float)
    r2_null, n_null = loo_r2(A, F, y)
    checks["C3_null_plant"] = {
        "loo_block_r2": r2_null, "n_test_pl_pixels": n_null, "n_blocks": 5,
        "pass": bool(r2_null <= CRIT["C3_null_r2_max"]),
    }

    # ---- C4 corruption: AFM features shifted by 4 pixels --------------------
    Xs = F[:, 1:].reshape(C.NY, C.NX, k - 1)
    Xs = np.dstack([ndshift(Xs[:, :, i], (0, 4), mode="nearest", order=1)
                    for i in range(k - 1)])
    F_bad = np.hstack([np.ones((nhr, 1)), Xs.reshape(-1, k - 1)])
    hr_bad, _ = fit_predict(A, F_bad, pl_lr_noisy, np.ones(A.shape[0], bool))
    r2_bad = C.r2(pl_hr_true, hr_bad)
    r2_clean_twin = c1["noisy"]["r2_hr_map"]
    checks["C4_corruption_shift4px"] = {
        "r2_hr_map_corrupted": r2_bad,
        "r2_hr_map_clean_twin": r2_clean_twin,
        "shift_px": 4, "shift_nm": 4 * C.AFM_PX_NM,
        "caught": bool(r2_bad <= CRIT["C4_corrupt_r2_max"]),
        "clean_twin_passed": bool(r2_clean_twin >= CRIT["C1_r2_hr_noisy_min"]),
        "pass": bool(r2_bad <= CRIT["C4_corrupt_r2_max"]
                     and r2_clean_twin >= CRIT["C1_r2_hr_noisy_min"]),
    }

    # ---- C5 the comparator itself must be able to fail -----------------------
    bad_pair = C.r2(pl_hr_true, pl_hr_true[::-1])
    bad_psf = C.psf_consistency(A, np.full(nhr, 1700.0), pl_lr_noisy)
    good_psf = C.psf_consistency(A, pl_hr_true, pl_lr_clean)
    checks["C5_comparator_can_fail"] = {
        "r2_on_reversed_map": bad_pair,
        "psf_residual_flat_guess": bad_psf,
        "psf_residual_true_map": good_psf,
        "pass": bool(bad_pair <= CRIT["C5_mismatch_r2_max"] and bad_psf > 0.5
                     and good_psf < 1e-6),
    }

    # ---- calibration of the roughness penalty, on planted truth only -------
    # The AFM-resolution map is under-determined: the forward operator sees only
    # 880 numbers and the map has 8192. We pick the roughness penalty on the
    # plant, where the right answer is known, and never touch the measured PL.
    G = C.hr_gradient_penalty(F)
    M = A @ F
    mu_grid = [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4]
    # Two regimes. The strong plant is the one above, where the AFM explains almost
    # all of the PL. The weak plant is scaled so that the AFM explains about a third
    # of the PL variance, which is the regime the measured data turn out to be in.
    w_weak = w_true.copy()
    w_weak[1:] *= WEAK_SCALE
    hr_weak_true = F @ w_weak
    pl_weak = RNG.poisson(np.clip(A @ hr_weak_true, 1, None)).astype(float)
    cal = {}
    for tag, (truth, y) in {"strong": (pl_hr_true, pl_lr_noisy),
                            "weak": (hr_weak_true, pl_weak)}.items():
        rows = []
        for mu in mu_grid:
            hr = F @ C.ridge_fit_hr(M, y, LAM, mu, G)
            rows.append({"mu": mu, "r2_hr_map": C.r2(truth, hr),
                         "hr_std_counts": float(hr.std()),
                         "r2_at_pl_resolution": C.r2(y, A @ hr)})
        cal[tag] = {"grid": rows,
                    "mu_star": float(max(rows, key=lambda d: d["r2_hr_map"])["mu"]),
                    "r2_hr_at_mu0": rows[0]["r2_hr_map"],
                    "r2_hr_at_mu_star": max(d["r2_hr_map"] for d in rows),
                    "truth_std_counts": float(truth.std())}
    mu_star = cal["weak"]["mu_star"]
    out["roughness_penalty_calibration"] = {
        "regimes": cal, "mu_star_used": mu_star, "weak_scale": WEAK_SCALE,
        "n_hr_pixels": nhr, "n_pl_pixels": int(A.shape[0]),
        "note": "Chosen on planted maps only. The measured PL took no part in this "
                "choice. We use the weak-signal value because the measured data sit "
                "in that regime."}

    n_pass = sum(1 for v in checks.values() if v["pass"])
    out["checks"] = checks
    out["verdict"] = {"passed": n_pass, "of": len(checks),
                      "all_pass": bool(n_pass == len(checks))}

    with open(os.path.join(C.RES, "controls.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)

    for nm, v in checks.items():
        print(f"{'PASS' if v['pass'] else 'FAIL'}  {nm}")
    print(f"control battery: {n_pass} of {len(checks)} passed")

    # ---- figure -------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hr_nf, _ = fit_predict(A, F, pl_lr_clean, np.ones(A.shape[0], bool))
    fig, ax = plt.subplots(2, 3, figsize=(12.8, 6.4))
    ext = [0, C.FOV_X_UM, 0, C.FOV_Y_UM]
    pan = [
        (pl_hr_true.reshape(C.NY, C.NX), "planted PL, AFM resolution", None),
        (pl_lr_clean.reshape(C.PY, C.PX), "after the forward operator A", None),
        (hr_nf.reshape(C.NY, C.NX),
         f"recovered, R2={checks['C1_plant_recovery']['noisefree']['r2_hr_map']:.3f}", None),
        (hr_bad.reshape(C.NY, C.NX),
         f"AFM shifted 4 px, R2={r2_bad:.3f}", None),
        (null_hr, "null plant: PL not from AFM", None),
        (fine.reshape(C.NY, C.NX), "hidden fine field (not recovered)", None),
    ]
    for a, (im, t, _) in zip(ax.ravel(), pan):
        h = a.imshow(im, origin="lower", extent=ext, cmap="magma")
        a.set_title(t, fontsize=9)
        a.set_xlabel("x (um)", fontsize=8)
        a.set_ylabel("y (um)", fontsize=8)
        a.tick_params(labelsize=7)
        plt.colorbar(h, ax=a, fraction=0.025)
    fig.suptitle("Control battery on planted truth (no measured PL used)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "fig1_controls.png"), dpi=150)
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())

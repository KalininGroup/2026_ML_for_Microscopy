"""Digital-twin study: certifying atom-position error bars with repeat frames.

Ground truth: a noise-free HAADF-STEM image of an SrTiO3 grain boundary from the
TEM-view digital twin (challenge 1.10 kit, pinned commit). TEM-view returns
noise-free data in headless acquisition, so the noise here is OURS, with known
statistics:
  counts  ~ Poisson(c * I0 / mean(I0))      c = mean detected counts per pixel per frame
  correlated condition: counts blurred along the fast-scan axis (Gaussian, sigma
  0.8 px), a detector/amplifier-bandwidth model that makes noise spatially
  correlated as in real STEM (whiteness ratio 1.7-7.9 on the real images).
Truth positions: the same joint fit on the noise-free (equally blurred) image,
so estimator bias cancels and only noise is tested.

Error bars on the same fitted positions (fit on the mean of N frames):
  naive    single-image white-noise model (Immerkaer) -> (J^T W J)^-1
  repeat   noise variance and spatial correlation measured from frame-to-frame
           residuals -> sandwich covariance H^-1 (J^T W S W J) H^-1
Coverage: fraction of true columns inside the 95% error ellipse
(Mahalanobis d^2 <= 5.991).
"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from atoms_challenge.baseline import predict
from atoms_challenge.metrics import match_coordinates

sys.path.insert(0, str(Path(__file__).parent))
from crlb import _correlation_matrix, fit_psf_width  # noqa: E402
from mle import HALF, refine  # noqa: E402
from noise_confidence import detection_snr, fit_noise_model  # noqa: E402

ROOT = Path(__file__).resolve().parent
CHI2_95 = 5.991
SCAN_SIGMA = 0.8
MAX_LAG = 3


def load_truth_image():
    I0 = np.load(ROOT / "sim" / "sto_dose1000_16frames.npy")[0].astype(float)
    return I0 / I0.mean()


def blur(img, correlated):
    return gaussian_filter1d(img, SCAN_SIGMA, axis=-1) if correlated else img


def frames(I0n, c, n, correlated, rng):
    counts = rng.poisson(c * I0n, size=(n,) + I0n.shape).astype(float)
    return blur(counts, correlated)


def truth_positions(I0n, correlated):
    clean = blur(I0n, correlated)
    det = predict(clean, 0.0, min_distance=4, threshold=0.05)["xy"]
    s = fit_psf_width(clean, det)
    xy, *_ = refine(clean, det, s, (1.0, 1e-6))
    return xy


def repeat_noise(F):
    """Per-frame noise model (a, b) and correlation rho from frame residuals."""
    n = len(F)
    Fbar = F.mean(0)
    E = (F - Fbar) * np.sqrt(n / (n - 1))
    v = (E**2).mean(0)
    edges = np.unique(np.quantile(Fbar, np.linspace(0, 1, 21)))
    cen, var, wts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (Fbar >= lo) & (Fbar <= hi)
        if sel.sum() > 30:
            cen.append(Fbar[sel].mean()); var.append(v[sel].mean()); wts.append(sel.sum())
    cen, var, wts = map(np.asarray, (cen, var, wts))
    A = np.column_stack([cen, np.ones_like(cen)]) * np.sqrt(wts)[:, None]
    (a, b), *_ = np.linalg.lstsq(A, var * np.sqrt(wts), rcond=None)
    if b < 0:
        a, b = float(np.sum(wts * cen * var) / np.sum(wts * cen**2)), 0.0
    sd = np.sqrt(np.maximum(a * Fbar + b, 1e-12))
    Z = E / sd
    H, W = Fbar.shape
    L = 2 * MAX_LAG + 1
    rho = np.zeros((L, L))
    for i, ly in enumerate(range(-MAX_LAG, MAX_LAG + 1)):
        for j, lx in enumerate(range(-MAX_LAG, MAX_LAG + 1)):
            r0, r1, c0, c1 = max(0, -ly), H - max(0, ly), max(0, -lx), W - max(0, lx)
            rho[i, j] = (Z[:, r0:r1, c0:c1] * Z[:, r0 + ly:r1 + ly, c0 + lx:c1 + lx]).mean() / (Z**2).mean()
    return float(a), float(b), rho


def analyse(F, model_repeat=None):
    """Fit the mean of frames F; return positions and both 2x2 covariances.

    model_repeat: (a, b, rho) per frame, or None to estimate it from F
    (needs >= 2 frames).
    """
    n = len(F)
    Fbar = F.mean(0)
    a_n, b_n = fit_noise_model(Fbar)  # naive: single image, white
    if model_repeat is None:
        model_repeat = repeat_noise(F)
    a_r, b_r, rho = model_repeat
    va, vb = a_r / n, b_r / n  # noise of the mean of n frames
    det = predict(Fbar, 1.0)["xy"]
    z = detection_snr(Fbar, det, (va, vb)) if len(det) else np.empty(0)
    strong = det[z > 5] if len(det) else det
    s = fit_psf_width(Fbar, strong) if len(strong) >= 3 else 2.15
    xy, A, B, vx_n, vy_n, d = refine(Fbar, det, s, (va, vb), return_design=True)
    J, w, mu = d["J"], d["w"], d["mu"]
    k = 2 * HALF + 1
    R = _correlation_matrix(rho, k)
    Hm = np.einsum("nki,nk,nkj->nij", J, w, J)
    Hinv = np.linalg.inv(Hm + 1e-12 * np.eye(4))
    sd = np.sqrt(np.maximum(va * mu + vb, 1e-12))
    Bm = J * (w * sd)[..., None]
    meat = np.einsum("nki,kl,nlj->nij", Bm, R, Bm)
    cov_rep = Hinv @ meat @ Hinv
    wn = 1.0 / np.maximum(a_n * mu + b_n, 1e-12)
    cov_naive = np.linalg.inv(np.einsum("nki,nk,nkj->nij", J, wn, J) + 1e-12 * np.eye(4))
    Js = J / sd[..., None]
    Rinv = np.linalg.inv(R)
    crlb = np.linalg.inv(np.einsum("nki,kl,nlj->nij", Js, Rinv, Js) + 1e-12 * np.eye(4))
    return {"xy": xy, "z": z, "cov_rep": cov_rep[:, :2, :2], "cov_naive": cov_naive[:, :2, :2],
            "crlb": crlb[:, :2, :2], "model_naive": (a_n, b_n), "model_repeat": (a_r, b_r), "rho": rho, "s": s}


def covered(xy, truth, cov):
    pairs, _ = match_coordinates(xy, truth, 1.5)
    if not len(pairs):
        return np.empty(0, bool), pairs
    e = xy[pairs[:, 0]] - truth[pairs[:, 1]]
    C = cov[pairs[:, 0]]
    d2 = np.einsum("ni,nij,nj->n", e, np.linalg.inv(C), e)
    return d2 <= CHI2_95, pairs


def certification(doses=(2, 10, 50), nframes=(4, 16), reps=10, seed=0):
    import pandas as pd

    I0n = load_truth_image()
    rng = np.random.default_rng(seed)
    rows = []
    for corr in (False, True):
        truth = truth_positions(I0n, corr)
        for c in doses:
            for n in nframes:
                for rep in range(reps):
                    F = frames(I0n, c, n, corr, rng)
                    r = analyse(F)
                    cov_r, pairs = covered(r["xy"], truth, r["cov_rep"])
                    cov_n, _ = covered(r["xy"], truth, r["cov_naive"])
                    e = np.hypot(*(r["xy"][pairs[:, 0]] - truth[pairs[:, 1]]).T) if len(pairs) else np.empty(0)
                    sig_r = np.sqrt(np.trace(r["cov_rep"][pairs[:, 0]], axis1=1, axis2=2) / 2)
                    sig_c = np.sqrt(np.trace(r["crlb"][pairs[:, 0]], axis1=1, axis2=2) / 2)
                    rows.append({"correlated": corr, "counts_per_px": c, "frames": n, "rep": rep,
                                 "found": len(pairs), "n_truth": len(truth),
                                 "cover_naive": cov_n.mean(), "cover_repeat": cov_r.mean(),
                                 "rms_err_px": float(np.sqrt((e**2).mean())),
                                 "sigma_repeat_px": float(np.median(sig_r)), "sigma_crlb_px": float(np.median(sig_c)),
                                 "rho_x": float(r["rho"][MAX_LAG, MAX_LAG + 1]),
                                 "a_naive": r["model_naive"][0], "a_repeat": r["model_repeat"][0]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = ROOT / "out" / "twin"
    out.mkdir(parents=True, exist_ok=True)
    df = certification()
    df.to_csv(out / "certification.csv", index=False)
    g = df.groupby(["correlated", "counts_per_px", "frames"]).mean(numeric_only=True)
    print(g[["found", "cover_naive", "cover_repeat", "rms_err_px", "sigma_repeat_px", "sigma_crlb_px", "rho_x"]].round(3).to_string())

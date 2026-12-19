"""Local versions of the nine Challenge 1.27 metrics."""

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.special import erf, ndtri
from skimage.metrics import structural_similarity

METRICS = (
    "nrmse",
    "nmae",
    "psnr",
    "ssim",
    "pearson",
    "crps",
    "calib_error",
    "coverage_90",
    "unc_err_corr",
)
_LEVELS = np.array([0.5, 0.8, 0.9, 0.95])
_QUANTILES = ndtri((1 + _LEVELS) / 2)
# structural_similarity's server defaults: uniform weights and sample covariance.
SSIM_WINDOW = 7


def ssim_reference_support(known):
    """Centres with a complete reference, including skimage's reflected edges.

    skimage requires both dimensions to accommodate its default 7x7 window.
    Unknown original values may never contribute, including via reflection.
    """
    if min(known.shape) < SSIM_WINDOW:
        return np.zeros_like(known, dtype=bool)
    return minimum_filter(known, size=SSIM_WINDOW, mode="reflect")


def _correlation(a, b):
    a_constant = np.all(a == a[0])
    b_constant = np.all(b == b[0])
    if a_constant and b_constant:
        return float(np.isclose(a[0], b[0]))
    if a_constant or b_constant:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    dot = np.einsum("i,i->", a, b)
    norm = np.sqrt(np.einsum("i,i->", a, a) * np.einsum("i,i->", b, b))
    return float(np.clip(dot / norm, -1.0, 1.0))


def _ssim(truth, holdout, prediction, known, data_range):
    windows = holdout & ssim_reference_support(known)
    count = int(windows.sum())
    if not count:
        return None, count
    # Both images need numeric buffers for the uniform filter. Every selected
    # window excludes these zeros and uses the original observations off H.
    reference = np.where(known, truth, 0.0)
    reconstructed = reference.copy()
    reconstructed[holdout] = prediction
    _, ssim_map = structural_similarity(
        reference,
        reconstructed,
        data_range=data_range,
        full=True,
    )
    return float(np.clip(ssim_map[windows].mean(), -1.0, 1.0)), count


def evaluate(truth, holdout, mean, std):
    """Score one case on H. NaNs in the original image represent its gaps M."""
    truth = np.asarray(truth, dtype=np.float64)
    holdout = np.asarray(holdout)
    mean = np.asarray(mean)
    std = np.asarray(std)
    if truth.ndim != 2 or any(a.shape != truth.shape for a in (holdout, mean, std)):
        raise ValueError("truth, holdout, mean and std must have the same 2D shape")
    if holdout.dtype != np.bool_:
        raise ValueError("holdout must be boolean")
    known = ~np.isnan(truth)
    if np.isinf(truth).any() or np.any(holdout & ~known):
        raise ValueError("holdout must contain only known finite reference values")

    n_holdout = int(holdout.sum())
    measured = truth[known]
    data_range = (float(np.ptp(measured)) or 1.0) if measured.size else None
    out = {"n_holdout": n_holdout, "data_range": data_range, "ssim_windows": 0}
    out.update(dict.fromkeys(METRICS))
    out.update({f"{name}_na_reason": None for name in METRICS})
    out.update(
        dict.fromkeys(("coverage_50", "coverage_80", "coverage_95", "coverage_90_gap"))
    )

    # Float32 is the prediction payload precision. Use float64 for reductions.
    missing = holdout | ~known
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        prediction = mean[missing].astype(np.float32).astype(np.float64)
        sigma = std[missing].astype(np.float32).astype(np.float64)
    if (
        not np.isfinite(prediction).all()
        or not np.isfinite(sigma).all()
        or (sigma <= 0).any()
    ):
        raise ValueError(
            "mean and std must be finite and std positive on missing pixels after float32 conversion"
        )
    if not n_holdout:
        out.update({f"{name}_na_reason": "empty_holdout" for name in METRICS})
        return out

    on_holdout = holdout[missing]
    prediction = prediction[on_holdout]
    observed = truth[holdout]
    sigma = np.maximum(sigma[on_holdout], 1e-6 * data_range)
    error = np.abs(prediction - observed)
    error_normalized = error / data_range
    nrmse = float(np.sqrt(np.mean(error_normalized**2)))
    z = error / sigma
    crps = error_normalized * erf(z / np.sqrt(2.0)) + sigma / data_range * (
        np.sqrt(2 / np.pi) * np.exp(-0.5 * z**2) - 1 / np.sqrt(np.pi)
    )
    coverage = np.array([np.mean(z <= quantile) for quantile in _QUANTILES])
    coverage_90 = float(np.mean(z <= 1.645))
    ssim, count = _ssim(truth, holdout, prediction, known, data_range)

    out.update(
        nrmse=nrmse,
        nmae=float(error_normalized.mean()),
        psnr=float(-20 * np.log10(max(nrmse, 1e-5))),
        ssim=ssim,
        ssim_windows=count,
        crps=float(crps.mean()),
        calib_error=float(np.mean(np.abs(coverage - _LEVELS))),
        coverage_50=float(coverage[0]),
        coverage_80=float(coverage[1]),
        coverage_90=coverage_90,
        coverage_95=float(coverage[3]),
        coverage_90_gap=abs(coverage_90 - 0.9),
    )
    if not count:
        out["ssim_na_reason"] = "no_full_reference_window"
    if n_holdout < 2:
        out["pearson_na_reason"] = "fewer_than_two_pixels"
        out["unc_err_corr_na_reason"] = "fewer_than_two_pixels"
    else:
        out["pearson"] = _correlation(observed, prediction)
        out["unc_err_corr"] = _correlation(sigma, error)
    return out

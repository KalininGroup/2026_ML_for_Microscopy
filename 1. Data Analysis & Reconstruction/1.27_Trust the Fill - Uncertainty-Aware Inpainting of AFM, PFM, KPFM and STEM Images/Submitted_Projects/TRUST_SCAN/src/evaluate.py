"""M1 - metricas locales que imitan las del servidor (solo pixeles faltantes, normalizadas por rango).

Sirven para iterar sin tocar el servidor. La nota oficial siempre sale de check().
"""
import numpy as np
from scipy.stats import norm
from skimage.metrics import structural_similarity

LEVELS = (0.50, 0.80, 0.90, 0.95)


def _gauss_crps(y, mu, sigma):
    s = np.maximum(sigma, 1e-12)
    z = (y - mu) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def metrics(truth, mean, std, mask):
    """Metricas de una imagen. `truth`, `mean`, `std`: 2D; `mask`: True = faltante (se puntua)."""
    rng_ = float(np.nanmax(truth) - np.nanmin(truth))
    rng_ = rng_ if rng_ > 0 else 1.0
    y, mu, sd = truth[mask], mean[mask], std[mask]
    err = mu - y
    mse = np.mean(err ** 2)
    out = {
        "nrmse": float(np.sqrt(mse) / rng_),
        "nmae": float(np.mean(np.abs(err)) / rng_),
        "psnr": float(10 * np.log10(rng_ ** 2 / max(mse, 1e-18))),
        "pearson": float(np.corrcoef(y, mu)[0, 1]) if y.size > 2 and np.std(y) > 0 and np.std(mu) > 0 else 0.0,
    }
    filled = np.where(mask, mean, truth)
    _, smap = structural_similarity(truth, filled, data_range=rng_, full=True)
    out["ssim"] = float(smap[mask].mean())
    out["crps"] = float(np.mean(_gauss_crps(y, mu, sd)) / rng_)
    covs = [np.mean(np.abs(err) <= norm.ppf(0.5 + p / 2) * sd) for p in LEVELS]
    out["calib_error"] = float(np.mean([abs(c - p) for c, p in zip(covs, LEVELS)]))
    out["coverage_90"] = float(np.mean(np.abs(err) <= 1.645 * sd))
    out["unc_err_corr"] = float(np.corrcoef(sd, np.abs(err))[0, 1]) if sd.std() > 0 and np.abs(err).std() > 0 else 0.0
    out["n"] = int(mask.sum())
    return out


def average(list_of_metrics):
    keys = [k for k in list_of_metrics[0] if k != "n"]
    return {k: float(np.nanmean([m[k] for m in list_of_metrics])) for k in keys}


def pretty(m):
    order = ["nrmse", "nmae", "psnr", "ssim", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr"]
    return "  ".join(f"{k}={m[k]:.4f}" for k in order if k in m)

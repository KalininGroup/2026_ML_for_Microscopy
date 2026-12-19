"""M3 - conjunto de rellenadores + incertidumbre por pixel + calibracion por tipo de hueco.

Idea:
  media  = promedio ponderado (pesos NNLS por tipo de hueco) de los rellenadores
  sigma  = k * (combinacion no negativa de: distancia al dato, gradiente local, desacuerdo entre metodos)
  k      = escala que hace que el 90 % de los errores caiga dentro de +-1.645 sigma (calibracion)
Todo se ajusta con huecos SINTETICOS sobre pixeles que si conocemos, por conjunto y por tipo de hueco.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import nnls

from evaluate import metrics
from fillers import FILLERS
from masks import synthetic_split

NAMES = list(FILLERS)
FEATURES = ["const", "dist", "grad", "spread", "dist*grad"]
SIGMA_FLOOR = 1e-3  # fraccion del rango


def fills_stack(masked):
    mu = np.nanmean(masked)
    return np.stack([np.nan_to_num(FILLERS[n](masked), nan=mu) for n in NAMES])


def features(stack, mask, R):
    """Caracteristicas por pixel, forma (H, W, 5). `mask` = pixeles faltantes (True) de la imagen."""
    d = ndi.distance_transform_edt(mask)
    ens = stack.mean(0)
    gy, gx = np.gradient(ndi.gaussian_filter(ens, 1.5))
    g = np.hypot(gy, gx) / R
    s = stack.std(0) / R
    dn = np.minimum(d, 64) / 16.0
    return np.stack([np.ones_like(dn), dn, g * 10, s * 10, dn * g * 10], axis=-1)


def make_cases(img, manifest_fracs, kind, n, rng):
    cases = []
    ids = list(img)
    for _ in range(n):
        sid = ids[int(rng.integers(len(ids)))]
        known = np.array(img[sid], dtype=np.float64)
        frac = float(rng.choice(manifest_fracs))
        masked, syn = synthetic_split(known, kind, frac, rng)
        if syn.sum() < 30:
            continue
        mu = float(np.nanmean(known))
        truth = np.where(np.isnan(known), mu, known)
        R = float(np.nanmax(known) - np.nanmin(known)) or 1.0
        cases.append({"masked": masked, "syn": syn, "truth": truth, "R": R, "mu": mu,
                      "stack": fills_stack(masked)})
    return cases


def _sub(a, n=60000, seed=0):
    if len(a) <= n:
        return a
    idx = np.random.default_rng(seed).choice(len(a), n, replace=False)
    return a[idx]


def fit(cases):
    """Ajusta pesos del conjunto, coeficientes de sigma y escala k con una lista de casos."""
    A = np.concatenate([((c["stack"][:, c["syn"]] - c["mu"]) / c["R"]).T for c in cases])
    y = np.concatenate([(c["truth"][c["syn"]] - c["mu"]) / c["R"] for c in cases])
    sel = np.random.default_rng(1).choice(len(y), min(len(y), 60000), replace=False)
    w, _ = nnls(A[sel], y[sel])
    w = w / w.sum() if w.sum() > 0 else np.full(len(NAMES), 1 / len(NAMES))

    Xs, Es = [], []
    for c in cases:
        ens = np.tensordot(w, c["stack"], axes=1)
        Xs.append(features(c["stack"], np.isnan(c["masked"]), c["R"])[c["syn"]])
        Es.append(np.abs(ens - c["truth"])[c["syn"]] / c["R"])
    X, E = np.concatenate(Xs), np.concatenate(Es)
    sel = np.random.default_rng(2).choice(len(E), min(len(E), 60000), replace=False)
    coef, _ = nnls(X[sel], E[sel])
    sig = np.maximum(X @ coef / 0.7979, SIGMA_FLOOR)
    k = _crps_optimal_k(E, sig)
    return {"weights": dict(zip(NAMES, map(float, w))), "coef": dict(zip(FEATURES, map(float, coef))),
            "k": k}


def _crps_optimal_k(E, sig):
    """Escala k que minimiza el CRPS gaussiano medio (regla de puntuacion propia): calibra y afina a la vez."""
    from scipy.stats import norm
    sel = np.random.default_rng(3).choice(len(E), min(len(E), 40000), replace=False)
    e, s0 = E[sel], sig[sel]
    best_k, best = 1.0, np.inf
    for k in np.geomspace(0.3, 4.0, 70):
        s = k * s0
        z = e / s
        crps = np.mean(s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1.0 / np.sqrt(np.pi)))
        if crps < best:
            best, best_k = crps, float(k)
    return best_k


def predict(masked, params):
    return predict_from_stack(masked, fills_stack(masked), params)


def predict_from_stack(masked, stack, params):
    mask = np.isnan(masked)
    known = masked[~mask]
    R = float(known.max() - known.min()) or 1.0
    w = np.array([params["weights"][n] for n in NAMES])
    mean = np.tensordot(w, stack, axes=1)
    X = features(stack, mask, R)
    coef = np.array([params["coef"][f] for f in FEATURES])
    sig = np.maximum(X @ coef / 0.7979, SIGMA_FLOOR) * params["k"] * R
    mean = np.where(mask, mean, masked)
    return mean, np.where(mask, sig, 0.0)


def evaluate(cases, params, k_override=None):
    p = dict(params)
    if k_override is not None:
        p["k"] = k_override
    out = []
    for c in cases:
        mean, std = predict_from_stack(c["masked"], c["stack"], p)
        out.append(metrics(c["truth"], mean, std, c["syn"]))
    return out

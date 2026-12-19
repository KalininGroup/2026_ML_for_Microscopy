"""Features de no-conformidad por imagen, sin usar ground truth.

Tres bloques:
  1. Estadistica de ruido: sigma_hat (MAD del high-pass) y rho_hat_x
     (autocorrelacion espacial horizontal del high-pass).
  2. Detecciones: densidad y contraste de picos.
  3. Estabilidad del panel de vistas: fraccion de columnas que persisten
     y su deriva media al perturbar la imagen.

El detector es SIEMPRE el mismo (baseline oficial del starter) y esta
congelado; solo cambia la imagen que entra.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .views import view_panel

# Minimo de columnas por vista para considerar la vista util.
MIN_DETECTIONS = 5


def noise_stats(image, highpass_sigma=2.0):
    """(sigma_hat, rho_hat_x) del high-pass de la imagen."""
    image = np.asarray(image, dtype=float)
    high = image - gaussian_filter(image, highpass_sigma)
    mad = np.median(np.abs(high - np.median(high)))
    sigma_hat = 1.4826 * mad
    # Autocorrelacion horizontal a un pixel de separacion.
    a = high[:, :-1].ravel()
    b = high[:, 1:].ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    rho_hat_x = float((a * b).sum() / denom) if denom > 0 else 0.0
    return float(sigma_hat), float(rho_hat_x)


def _match_counts(reference_xy, view_xy, tolerance):
    """Para cada referencia, 1 si alguna vista la detecta dentro de tolerancia.

    Asignacion uno-a-uno (Hungarian) para que una sola deteccion de la vista
    no cuente dos columnas de referencia.
    """
    if len(reference_xy) == 0 or len(view_xy) == 0:
        return np.zeros(len(reference_xy), dtype=int), np.zeros(len(reference_xy))
    dist = cdist(reference_xy, view_xy)
    rows, cols = linear_sum_assignment(dist)
    ok = dist[rows, cols] <= tolerance
    counts = np.zeros(len(reference_xy), dtype=int)
    drifts = np.full(len(reference_xy), np.nan)
    counts[rows[ok]] = 1
    drifts[rows[ok]] = dist[rows[ok], cols[ok]]
    return counts, drifts


def _xy_of(out):
    """El predictor del starter devuelve un dict; toleramos tambien un array."""
    if isinstance(out, dict):
        return np.asarray(out["xy"], dtype=float).reshape(-1, 2)
    return np.asarray(out, dtype=float).reshape(-1, 2)


def stability_features(image, predict, sigma_hat, tolerance=2.0, seed=0, **panel_kw):
    """Features de estabilidad del panel de vistas + conteo del detector.

    Devuelve un dict con:
      n_detect        - columnas detectadas en la imagen original
      density         - n_detect / area (millones de px)
      persistence     - media de fraccion de vistas que recuperan cada columna
      frac_unstable   - fraccion de columnas presentes en <50% de las vistas
      drift_mean      - deriva media (px) de las columnas estables
      n_views         - vistas usadas
      detect_ratio_min - min(n_detect_vista)/n_detect (estabilidad del conteo)
    """
    from atoms_challenge.baseline import predict as default_predict

    predict = predict or default_predict
    image = np.asarray(image, dtype=float)
    baseline_xy = _xy_of(predict(image))
    n = len(baseline_xy)

    views = view_panel(image, sigma_hat, seed=seed, **panel_kw)
    counts = np.zeros(n, dtype=int)
    drift_sum = np.zeros(n, dtype=float)
    drift_n = np.zeros(n, dtype=float)
    n_view_list = []

    for _, view_image, (dx, dy) in views:
        view_xy = _xy_of(predict(view_image))
        if dx or dy:
            view_xy = view_xy - np.array([dx, dy])  # volver al marco original
        n_view_list.append(len(view_xy))
        if n == 0:
            continue
        c, d = _match_counts(baseline_xy, view_xy, tolerance)
        counts += c
        drift_sum += np.nan_to_num(d, nan=0.0)
        drift_n += (~np.isnan(d)).astype(float)

    n_views = max(len(views), 1)
    persistence = counts / n_views if n else np.zeros(0)
    drift = np.divide(drift_sum, drift_n, out=np.zeros(n), where=drift_n > 0)

    if n:
        stable_mask = counts >= max(2, n_views // 2)
        drift_mean = float(drift[stable_mask].mean()) if stable_mask.any() else 0.0
        frac_unstable = float((counts < max(2, n_views // 2)).mean())
        persistence_mean = float(persistence.mean())
        persistence_min = float(persistence.min())
        frac_zero = float((counts == 0).mean())
    else:
        drift_mean = frac_unstable = persistence_mean = persistence_min = frac_zero = 0.0

    area = image.size / 1e6
    detect_ratio_min = float(min(n_view_list) / n) if n and n_view_list else 0.0

    return {
        "n_detect": int(n),
        "density": float(n / max(area, 1e-9)),
        "persistence_mean": persistence_mean,
        "persistence_min": persistence_min,
        "frac_unstable": frac_unstable,
        "frac_zero_seen": frac_zero,
        "drift_mean": drift_mean,
        "detect_ratio_min": detect_ratio_min,
        "n_views": int(n_views),
    }


def image_features(image, predict=None, seed=0):
    """Vector de features por imagen (dict), sin ground truth.

    Las features de intensidad se computan sobre la imagen escalada a su
    rango percentil [1, 99] (la misma normalizacion que hace el detector
    internamente): asi son invariantes a las unidades de conteo, que
    difieren entre el sintetico (orden 1) y el experimental (orden 10^3).
    """
    image = np.asarray(image, dtype=float)
    lo, hi = np.percentile(image, [1, 99])
    scaled = (image - lo) / max(hi - lo, 1e-12)
    sigma_hat, rho_hat_x = noise_stats(scaled)
    # Contraste de picos: percentil 99.5 - percentil 50 sobre el high-pass.
    high = scaled - gaussian_filter(scaled, 2.0)
    peak_contrast = float(np.percentile(high, 99.5) - np.median(high))
    feats = {
        "sigma_hat": sigma_hat,
        "rho_hat_x": rho_hat_x,
        "peak_contrast": peak_contrast,
    }
    # El detector ya escala internamente; pasamos la imagen cruda para que
    # el panel de vistas y su sigma_hat (calculado sobre scaled) coexistan:
    # usamos scaled en todo para que las vistas midan la misma cosa.
    feats.update(stability_features(scaled, predict, sigma_hat, seed=seed))
    return feats


FEATURE_KEYS = [
    "sigma_hat",
    "rho_hat_x",
    "peak_contrast",
    "n_detect",
    "density",
    "persistence_mean",
    "persistence_min",
    "frac_unstable",
    "frac_zero_seen",
    "drift_mean",
    "detect_ratio_min",
]


def feature_vector(feats):
    """Vector numerico en orden FEATURE_KEYS."""
    return np.array([float(feats[k]) for k in FEATURE_KEYS], dtype=float)

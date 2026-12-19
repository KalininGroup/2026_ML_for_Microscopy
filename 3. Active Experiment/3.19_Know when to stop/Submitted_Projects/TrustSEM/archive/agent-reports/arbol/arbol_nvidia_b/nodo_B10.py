"""Candidato rama B - nvidia_b, nodo B10: señal de duda por separacion bimodal del histograma.

Hipótesis: en BSE el carburo es más oscuro que la matriz en las 12 regiones. Si los dos modos
de fase (carburo oscuro, matriz brillante) están bien separados en el histograma de gris, el
umbrado y la fracción son fiables; si se solapan, la medida es poco fiable. Riesgo computable
sin máscara y que varía imagen a imagen dentro de una misma muestra (señal B, P5).
"""
import numpy as np

from reliable_sem.core import normalize


def _otsu_threshold(a):
    hist, edges = np.histogram(a, bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 127.0
    cdf = np.cumsum(hist)
    mean_total = np.dot(np.arange(256), hist) / total
    sum_b = 0.0
    w_b = 0.0
    best_t, best_var = 0, 0.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        mu_b = sum_b / w_b
        mu_f = (mean_total * total - sum_b) / w_f
        var_between = w_b * w_f * (mu_b - mu_f) ** 2 / (total * total)
        if var_between > best_var:
            best_var = var_between
            best_t = t
    return float(best_t)


def _riesgo_separacion(img):
    """Riesgo en (0,1): alto si los modos oscuro (carburo) y brillante (matriz) se solapan."""
    a = np.asarray(img, dtype=np.float64).ravel()
    t = _otsu_threshold(a)
    osc = a[a <= t]
    br = a[a > t]
    if osc.size == 0 or br.size == 0:
        return 1.0, 0.5
    mu_o, sd_o = osc.mean(), osc.std()
    mu_b, sd_b = br.mean(), br.std()
    separacion = (mu_b - mu_o) / (sd_o + sd_b + 1e-6)
    riesgo = 1.0 / (1.0 + max(separacion, 0.0))
    fraccion = float(osc.size / a.size)
    return float(np.clip(riesgo, 0.0, 1.0)), fraccion


class Metodo:
    def fit(self, entrenamiento):
        self.media = float(
            np.mean([entrenamiento.label(r["roi"]).mean() for r in entrenamiento.regions])
        )

    def decidir(self, replay):
        obs = replay.request("bse_low")
        riesgo, fraccion = _riesgo_separacion(obs.image)
        frac = float(np.clip(fraccion, 0.0, 1.0))
        # Suaviza hacia la media de entrenamiento cuando la separacion es baja (poco fiable).
        frac = float(np.clip(0.6 * frac + 0.4 * self.media, 0.0, 1.0))
        return {"fraction": frac, "accept": True, "risk": riesgo}

"""Candidato rama B - nvidia_b, nodo B11: señal de duda por dwell de la vista actual.

Hipótesis: Nital se adquiere a 0,3 µs y Vilella a 0,5 µs (ataque y dwell van juntos); el carburo
es más oscuro que la matriz en las 12 regiones. Menor dwell = menos señal por píxel = más ruido
= medida de fracción menos fiable. Dentro de una muestra hay 2 regiones Nital (0,3 µs) y 2
Vilella (0,5 µs), por lo que el dwell distingue imágenes dentro de una misma muestra (señal B,
P5), no sólo muestra. Vilella-solo da 11,73 pp; Nital es la difícil.
"""
import numpy as np

from reliable_sem.core import normalize


def _otsu_threshold(a):
    hist, edges = np.histogram(a, bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 127.0
    mean_total = np.dot(np.arange(256), hist) / total
    cdf = np.cumsum(hist)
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


def _fraccion_oscura(img):
    a = np.asarray(img, dtype=np.float64).ravel()
    t = _otsu_threshold(a)
    osc = a[a <= t]
    return float(osc.size / a.size)


class Metodo:
    def fit(self, entrenamiento):
        self.media = float(
            np.mean([entrenamiento.label(r["roi"]).mean() for r in entrenamiento.regions])
        )

    def decidir(self, replay):
        obs = replay.request("bse_low")
        dwell = float(replay.available.get("bse_low", 0.0))
        # Nital ~0.3 µs (duro, ruidoso) vs Vilella ~0.5 µs (mas fiable). Umbral 0.4 µs.
        riesgo = 1.0 if dwell < 4.0e-7 else 0.0
        frac = float(np.clip(_fraccion_oscura(obs.image), 0.0, 1.0))
        frac = float(np.clip(0.6 * frac + 0.4 * self.media, 0.0, 1.0))
        return {"fraction": frac, "accept": True, "risk": riesgo}

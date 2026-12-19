"""Candidato B (MiMo) — clasificador de píxeles sobre rasgos multiescala de `bse_low`.

Hipótesis (PROMPTAZO §3): las etiquetas salen de un clasificador de píxeles multiescala
(WEKA); un bosque de árboles sobre rasgos parecidos (gaussianas, gradiente, Hessiano)
entrenado con píxeles de los especímenes de entrenamiento puede acercarse más que un
umbral global.
  * fracción = media de la predicción binaria del bosque con clases balanceadas:
    con pérdida balanceada el umbral 0.5 es la frontera de máxima verosimilitud,
    libre del prior del espécimen de entrenamiento (la media de P cruda y el Otsu
    sobre P se mantuvieron ancladas al prior: intentos 1–4).
  * riesgo   = ambigüedad media del bosque: mean(4·p·(1−p)) ∈ [0,1].
  * accept   = True siempre (cobertura 1; el riesgo se reporta, no filtra).
Además: cada canal de rasgos se transforma a su rango intra-imagen (CDF, 256 bins)
para reducir la deriva de contraste entre especímenes; varianza local y rango local
(como en WEKA). Solo se pide `bse_low`. Sin fuga: fit() solo usa `entrenamiento`.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier

from reliable_sem.core import normalize

PIXELES_POR_REGION = 8000
SUBMUESTRA_PREDICCION = 100000
N_ESTIMADORES = 120
MAX_DEPTH = 16
MIN_SAMPLES_LEAF = 30
SEMILLA = 12345
BINS_RANGO = 256


def _rango01(ch):
    """Transforma un canal a su rango empírico intra-imagen ∈ (0,1] (CDF, 256 bins)."""
    h, edges = np.histogram(ch, bins=BINS_RANGO)
    cdf = np.cumsum(h).astype(np.float64)
    cdf /= max(cdf[-1], 1.0)
    idx = np.clip(np.searchsorted(edges, ch, side="right") - 1, 0, BINS_RANGO - 1)
    return cdf[idx].astype(np.float32)


def _var_local(a, s):
    m = gaussian_filter(a, s)
    m2 = gaussian_filter(a * a, s)
    return np.maximum(m2 - m * m, 0.0) ** 0.5


def _rasgos(a):
    """Imagen normalizada (H,W) float -> rasgos por píxel (H,W,F) float32 en rango."""
    fs = [a]
    for s in (1.0, 2.0, 4.0, 8.0):
        fs.append(gaussian_filter(a, s))
    for s in (1.0, 3.0):
        sm = gaussian_filter(a, s)
        gy, gx = np.gradient(sm)
        fs.append(np.hypot(gx, gy))
    fs.append(gaussian_filter(a, 2.0, order=(2, 0)))
    fs.append(gaussian_filter(a, 2.0, order=(1, 1)))
    fs.append(gaussian_filter(a, 2.0, order=(0, 2)))
    fs.append(a - gaussian_filter(a, 1.0))
    fs.append(_var_local(a, 2.0))
    fs.append(_var_local(a, 4.0))
    fs.append(maximum_filter(a, size=5) - minimum_filter(a, size=5))
    return np.stack([_rango01(c) for c in fs], axis=-1)


class Metodo:
    def fit(self, entrenamiento):
        rng = np.random.default_rng(SEMILLA)
        xs, ys = [], []
        for r in entrenamiento.regions:
            img = entrenamiento.image(r["roi"], "bse_low")
            lab = entrenamiento.label(r["roi"])
            f = _rasgos(normalize(img))
            n = int(lab.size)
            idx = rng.choice(n, size=min(PIXELES_POR_REGION, n), replace=False)
            xs.append(f.reshape(-1, f.shape[-1])[idx])
            ys.append(np.asarray(lab).reshape(-1)[idx])
        X = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        self.bosque = RandomForestClassifier(
            n_estimators=N_ESTIMADORES,
            max_depth=MAX_DEPTH,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEMILLA,
        )
        self.bosque.fit(X, y)
        self._clase_pos = None
        if len(self.bosque.classes_) > 1:
            self._clase_pos = int(np.flatnonzero(self.bosque.classes_)[0])
        self._clase_unica = self.bosque.classes_[0] if len(self.bosque.classes_) == 1 else None

    def _proba(self, X):
        if self._clase_unica is not None:
            return np.full(X.shape[0], 1.0 if bool(self._clase_unica) else 0.0, dtype=np.float64)
        return self.bosque.predict_proba(X)[:, self._clase_pos]

    def decidir(self, replay):
        obs = replay.request("bse_low")
        f = _rasgos(normalize(obs.image))
        flat = f.reshape(-1, f.shape[-1])
        if flat.shape[0] > SUBMUESTRA_PREDICCION:
            rng = np.random.default_rng(SEMILLA + 1)
            idx = rng.choice(flat.shape[0], size=SUBMUESTRA_PREDICCION, replace=False)
            flat = flat[idx]
        p = self._proba(flat)
        fraction = float(np.mean(p > 0.5))
        risk = float(np.mean(4.0 * p * (1.0 - p)))
        return {"fraction": fraction, "accept": True, "risk": risk}

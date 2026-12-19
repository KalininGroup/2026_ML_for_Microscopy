"""Nodo C5 (rama C, deepseek_c): puerta por "valle" (fracción de píxeles en la zona ambigua del histograma).

Hijo de C4. Mismo esqueleto (dos bosques low/high), pero la decisión usa OTRA señal barata: la anchura del
valle entre los dos modos del histograma normalizado (píxeles cerca del umbral de Otsu). Hipótesis: la vista
cara ayuda donde el límite carburo/matriz es difuso (valle ancho). UMBRAL 0,25 a priori. Sirve para ver si el
hallazgo de C4 es específico del "ruido" o si cualquier señal de calidad de imagen (todas confundidas con el
espécimen) reproduce la puerta.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier

from reliable_sem.core import normalize

UMBRAL = 0.25
PIXELES_POR_IMAGEN = 8000
SUBMUESTRA_PREDICCION = 100000
N_ESTIMADORES, MAX_DEPTH, MIN_SAMPLES_LEAF, BINS_RANGO = 120, 16, 30, 256
SEMILLA = 12345


def _rango01(ch):
    h, edges = np.histogram(ch, bins=BINS_RANGO)
    cdf = np.cumsum(h).astype(np.float64)
    cdf /= max(cdf[-1], 1.0)
    idx = np.clip(np.searchsorted(edges, ch, side="right") - 1, 0, BINS_RANGO - 1)
    return cdf[idx].astype(np.float32)


def _var_local(a, s):
    m, m2 = gaussian_filter(a, s), gaussian_filter(a * a, s)
    return np.maximum(m2 - m * m, 0.0) ** 0.5


def _rasgos(a):
    fs = [a] + [gaussian_filter(a, s) for s in (1.0, 2.0, 4.0, 8.0)]
    for s in (1.0, 3.0):
        gy, gx = np.gradient(gaussian_filter(a, s))
        fs.append(np.hypot(gx, gy))
    fs += [gaussian_filter(a, 2.0, order=o) for o in ((2, 0), (1, 1), (0, 2))]
    fs += [a - gaussian_filter(a, 1.0), _var_local(a, 2.0), _var_local(a, 4.0),
           maximum_filter(a, size=5) - minimum_filter(a, size=5)]
    return np.stack([_rango01(c) for c in fs], axis=-1)


def _valle(img):
    an = normalize(img)
    counts, edges = np.histogram(an, bins=64, range=(0, 1))
    c = (edges[1:] + edges[:-1]) / 2
    p = counts / counts.sum()
    w = np.cumsum(p); mu = np.cumsum(p * c)
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    T = float(c[np.argmax(between)])
    return float(np.mean(np.abs(an - T) < 0.10))


def _muestrear(img, lab, rng):
    f = _rasgos(normalize(img))
    idx = rng.choice(lab.size, size=min(PIXELES_POR_IMAGEN, lab.size), replace=False)
    return f.reshape(-1, f.shape[-1])[idx], np.asarray(lab).reshape(-1)[idx]


def _entrenar_bosque(ent, vista):
    rng = np.random.default_rng(SEMILLA)
    xs, ys = [], []
    for r in ent.regions:
        x, y = _muestrear(ent.image(r["roi"], vista), ent.label(r["roi"]), rng)
        xs.append(x); ys.append(y)
    X, y = np.concatenate(xs), np.concatenate(ys)
    bosque = RandomForestClassifier(n_estimators=N_ESTIMADORES, max_depth=MAX_DEPTH,
                                    min_samples_leaf=MIN_SAMPLES_LEAF, class_weight="balanced",
                                    n_jobs=-1, random_state=SEMILLA).fit(X, y)
    pos = int(np.flatnonzero(bosque.classes_)[0]) if len(bosque.classes_) > 1 else None
    return bosque, pos


def _predecir(bosque, pos, obs):
    feats = _rasgos(normalize(obs.image))
    f = feats.reshape(-1, feats.shape[-1])
    if f.shape[0] > SUBMUESTRA_PREDICCION:
        f = f[np.random.default_rng(SEMILLA + 1).choice(f.shape[0], size=SUBMUESTRA_PREDICCION, replace=False)]
    p = bosque.predict_proba(f)[:, pos] if pos is not None else np.zeros(f.shape[0])
    return float(np.mean(p > 0.5)), float(np.mean(4 * p * (1 - p)))


class Metodo:
    def fit(self, ent):
        self.bosque_low, self.pos_low = _entrenar_bosque(ent, "bse_low")
        self.bosque_high, self.pos_high = _entrenar_bosque(ent, "bse_high")

    def decidir(self, replay):
        obs_low = replay.request("bse_low")
        if _valle(obs_low.image) > UMBRAL:
            obs = replay.request("bse_high")
            frac, risk = _predecir(self.bosque_high, self.pos_high, obs)
        else:
            frac, risk = _predecir(self.bosque_low, self.pos_low, obs_low)
        return {"fraction": frac, "accept": True, "risk": risk}

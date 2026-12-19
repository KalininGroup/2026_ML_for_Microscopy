"""Nodo B8 (rama B, deepseek): desacuerdo entre dos estimadores como señal de duda.

Base sin cambios en la FRACCIÓN: claude_code_r2.py (bosque por píxel multiescala, rasgos por rango
intra-imagen, bse_low, EXTRA=0, SHRINK=1.0, SEED=12345) -> fracción casi constante f_base (MAE 13,96).

Nuevo SOLO en `risk`: entreno un segundo bosque con rasgos locales SIN normalización por rango
(la idea A2.12 de nvidia, corr +0,55, dispersión 0,39) -> f_alt, que sí se mueve con la imagen.
risk = |f_alt - f_base|. Si el estimador invariante (f_base) y el que responde a la cantidad real
(f_alt) discrepan, la fracción se aleja del prior de entrenamiento y la medida plana es poco fiable.
Sin fuga: fit() solo usa `entrenamiento`; decidir() solo replay.request("bse_low").
"""
import os

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier

from reliable_sem.core import normalize

EXTRA = os.environ.get("EXTRA", "0") == "1"
SHRINK = float(os.environ.get("SHRINK", "1.0"))
IMAGENES_EXTRA_POR_ESPECIMEN = 30
PIXELES_POR_IMAGEN = 8000
SUBMUESTRA_PREDICCION = 100000
N_ESTIMADORES, MAX_DEPTH, MIN_SAMPLES_LEAF, BINS_RANGO = 120, 16, 30, 256
SEMILLA = int(os.environ.get("SEED", "12345"))
VISTA = os.environ.get("VISTA", "bse_low")


def _rango01(ch):
    h, edges = np.histogram(ch, bins=BINS_RANGO)
    cdf = np.cumsum(h).astype(np.float64)
    cdf /= max(cdf[-1], 1.0)
    idx = np.clip(np.searchsorted(edges, ch, side="right") - 1, 0, BINS_RANGO - 1)
    return cdf[idx].astype(np.float32)


def _var_local(a, s):
    m, m2 = gaussian_filter(a, s), gaussian_filter(a * a, s)
    return np.maximum(m2 - m * m, 0.0) ** 0.5


def _rasgos_rango(a):
    fs = [a] + [gaussian_filter(a, s) for s in (1.0, 2.0, 4.0, 8.0)]
    for s in (1.0, 3.0):
        gy, gx = np.gradient(gaussian_filter(a, s))
        fs.append(np.hypot(gx, gy))
    fs += [gaussian_filter(a, 2.0, order=o) for o in ((2, 0), (1, 1), (0, 2))]
    fs += [a - gaussian_filter(a, 1.0), _var_local(a, 2.0), _var_local(a, 4.0),
           maximum_filter(a, size=5) - minimum_filter(a, size=5)]
    return np.stack([_rango01(c) for c in fs], axis=-1)


def _rasgos_locales_sin_rango(a):
    return np.stack([a, gaussian_filter(a, 2.0), _var_local(a, 2.0),
                     _var_local(a, 4.0), maximum_filter(a, size=5) - minimum_filter(a, size=5)],
                    axis=-1)


def _rasgos_alt(a):
    return np.concatenate([_rasgos_rango(a), _rasgos_locales_sin_rango(a)], axis=-1)


def _muestrear(img, lab, rng, rasgos):
    f = rasgos(normalize(img))
    idx = rng.choice(lab.size, size=min(PIXELES_POR_IMAGEN, lab.size), replace=False)
    return f.reshape(-1, f.shape[-1])[idx], np.asarray(lab).reshape(-1)[idx]


def _entrenar(X, y):
    return RandomForestClassifier(n_estimators=N_ESTIMADORES, max_depth=MAX_DEPTH,
                                  min_samples_leaf=MIN_SAMPLES_LEAF, class_weight="balanced",
                                  n_jobs=-1, random_state=SEMILLA).fit(X, y)


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(SEMILLA)
        xb, yb, xa, ya = [], [], [], []
        for r in ent.regions:
            lab = ent.label(r["roi"])
            x, y = _muestrear(ent.image(r["roi"], VISTA), lab, rng, _rasgos_rango)
            xb.append(x); yb.append(y)
            x, y = _muestrear(ent.image(r["roi"], VISTA), lab, rng, _rasgos_alt)
            xa.append(x); ya.append(y)
        self.media = float(np.mean([ent.label(r["roi"]).mean() for r in ent.regions]))
        self.bosque_base = _entrenar(np.concatenate(xb), np.concatenate(yb))
        self.bosque_alt = _entrenar(np.concatenate(xa), np.concatenate(ya))
        self.pos_b = int(np.flatnonzero(self.bosque_base.classes_)[0]) if len(self.bosque_base.classes_) > 1 else None
        self.pos_a = int(np.flatnonzero(self.bosque_alt.classes_)[0]) if len(self.bosque_alt.classes_) > 1 else None
        self._idx = None

    def _frac(self, bosque, pos, f):
        if f.shape[0] > SUBMUESTRA_PREDICCION:
            if self._idx is None or len(self._idx) != f.shape[0]:
                self._idx = np.random.default_rng(SEMILLA + 1).choice(f.shape[0], size=SUBMUESTRA_PREDICCION, replace=False)
            f = f[self._idx]
        p = bosque.predict_proba(f)[:, pos] if pos is not None else np.zeros(f.shape[0])
        return float(np.mean(p > 0.5))

    def decidir(self, replay):
        obs = replay.request(VISTA)
        a = normalize(obs.image)
        fb = self._frac(self.bosque_base, self.pos_b, _rasgos_rango(a).reshape(-1, 14))
        fa = self._frac(self.bosque_alt, self.pos_a, _rasgos_alt(a).reshape(-1, 19))
        frac = float(np.clip(SHRINK * fb + (1 - SHRINK) * self.media, 0, 1))
        return {"fraction": frac, "accept": True, "risk": float(abs(fa - fb))}

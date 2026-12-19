"""Nodo B8b (rama B, deepseek): B8 corregido — mismo muestreo para los dos bosques.

B8 tenía un fallo: muestreaba con el MISMO rng dos veces por región (base y alternativo), así el
bosque base no era idéntico al de claude_code_r2 (fracción 14,19 en vez de 13,96). Aquí se muestrea
UNA vez por región (mismos índices para ambos bosques): el desacuerdo entre fracciones proviene solo
de los rasgos, no del muestreo.

- bosque base: 14 rasgos por rango (idéntico a A2) -> f_base (fracción = 13,96 exacto).
- bosque alt: 14 rango + 5 locales SIN rango (A2.12 nvidia) -> f_alt (se mueve con la imagen).
- fraction = f_base; risk = |f_alt - f_base|.
Sin fuga: fit() solo usa `entrenamiento`; decidir() solo replay.request("bse_low").
"""
import os

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier

from reliable_sem.core import normalize

SHRINK = float(os.environ.get("SHRINK", "1.0"))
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


def _locales_sin_rango(a):
    return np.stack([a, gaussian_filter(a, 2.0), _var_local(a, 2.0),
                     _var_local(a, 4.0), maximum_filter(a, size=5) - minimum_filter(a, size=5)],
                    axis=-1)


def _rasgos_alt(a):
    return np.concatenate([_rasgos_rango(a), _locales_sin_rango(a)], axis=-1)


def _entrenar(X, y):
    return RandomForestClassifier(n_estimators=N_ESTIMADORES, max_depth=MAX_DEPTH,
                                  min_samples_leaf=MIN_SAMPLES_LEAF, class_weight="balanced",
                                  n_jobs=-1, random_state=SEMILLA).fit(X, y)


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(SEMILLA)
        xb, yb, xa, ya = [], [], [], []
        for r in ent.regions:
            img = normalize(ent.image(r["roi"], VISTA))
            lab = np.asarray(ent.label(r["roi"])).reshape(-1)
            fb_ = _rasgos_rango(img).reshape(-1, 14)
            fa_ = _rasgos_alt(img).reshape(-1, 19)
            idx = rng.choice(lab.size, size=min(PIXELES_POR_IMAGEN, lab.size), replace=False)
            xb.append(fb_[idx]); yb.append(lab[idx])
            xa.append(fa_[idx]); ya.append(lab[idx])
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
        a = normalize(replay.request(VISTA).image)
        fb = self._frac(self.bosque_base, self.pos_b, _rasgos_rango(a).reshape(-1, 14))
        fa = self._frac(self.bosque_alt, self.pos_a, _rasgos_alt(a).reshape(-1, 19))
        frac = float(np.clip(SHRINK * fb + (1 - SHRINK) * self.media, 0, 1))
        return {"fraction": frac, "accept": True, "risk": float(abs(fa - fb))}

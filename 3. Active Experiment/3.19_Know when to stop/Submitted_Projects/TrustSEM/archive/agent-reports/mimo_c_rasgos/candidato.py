"""Candidato mimo_c_rasgos: rasgos morfológicos y normalización local robustos al cambio de espécimen.

Familia (PREREGISTRO-MIMO): rasgos/normalización robustos al cambio de espécimen (morfología,
varias escalas, normalización local). Base: clasificador de píxeles de B
(trabajo-3.19/candidatos/claude_code_r2.py): bosque balanceado sobre rasgos multiescala con
normalización por rango intra-imagen, frontera 0,5, vista bse_low.
Un interruptor por experimento (atribución en NOTAS.md):
  MORF=1  añade canales morfológicos: top-hat multiscale, min-max local, DoG, blob scale-norm, contraste local.
  AUG=N   entrena con N copias aumentadas por región (recorte-escalado = jitter de escala morfológica).
Sin fuga: fit() solo usa `entrenamiento`; decidir() solo usa replay.request("bse_low").
"""
import os

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter, zoom
from sklearn.ensemble import RandomForestClassifier

from reliable_sem.core import normalize

MORF = os.environ.get("MORF", "1") == "1"
AUG = int(os.environ.get("AUG", "0"))
BINS_RANGO = 256
PIXELES_POR_IMAGEN = 8000
SUBMUESTRA_PREDICCION = 100000
N_ESTIMADORES, MAX_DEPTH, MIN_SAMPLES_LEAF = 120, 16, 30
SEMILLA = int(os.environ.get("SEED", "12345"))
VISTA = "bse_low"
RADIOS = (5, 11, 25)


def _rango01(ch):
    h, edges = np.histogram(ch, bins=BINS_RANGO)
    cdf = np.cumsum(h).astype(np.float64)
    cdf /= max(cdf[-1], 1.0)
    idx = np.clip(np.searchsorted(edges, ch, side="right") - 1, 0, BINS_RANGO - 1)
    return cdf[idx].astype(np.float32)


def _var_local(a, s):
    m, m2 = gaussian_filter(a, s), gaussian_filter(a * a, s)
    return np.maximum(m2 - m * m, 0.0) ** 0.5


def _tophat(a, k):
    return a - maximum_filter(minimum_filter(a, size=k), size=k)


def _minmax_local(a, r):
    lo, hi = minimum_filter(a, size=r), maximum_filter(a, size=r)
    return (a - lo) / (hi - lo + 1e-6)


def _rasgos(a):
    fs = [a] + [gaussian_filter(a, s) for s in (1.0, 2.0, 4.0, 8.0)]
    for s in (1.0, 3.0):
        gy, gx = np.gradient(gaussian_filter(a, s))
        fs.append(np.hypot(gx, gy))
    fs += [gaussian_filter(a, 2.0, order=o) for o in ((2, 0), (1, 1), (0, 2))]
    fs += [a - gaussian_filter(a, 1.0), _var_local(a, 2.0), _var_local(a, 4.0),
           maximum_filter(a, size=5) - minimum_filter(a, size=5)]
    if MORF:
        for k in RADIOS:
            fs.append(_tophat(a, k))
        for r in RADIOS:
            fs.append(_minmax_local(a, r))
        dogs = []
        for s in (1.0, 2.0, 4.0):
            d = gaussian_filter(a, s) - gaussian_filter(a, 2.0 * s)
            dogs.append(d)
            fs.append(d)
        fs.append(np.maximum.reduce([s * d for s, d in zip((1.0, 2.0, 4.0), dogs)]))
        fs.append((a - gaussian_filter(a, 8.0)) / (_var_local(a, 8.0) + 1e-6))
        fs.append(gaussian_filter(a, 2.0) - gaussian_filter(a, 16.0))
    return np.stack([_rango01(c) for c in fs], axis=-1)


def _ajustar1024(a, order):
    out = zoom(a, (1024.0 / a.shape[0], 1024.0 / a.shape[1]), order=order)
    if out.shape[0] < 1024 or out.shape[1] < 1024:
        pad = np.zeros((1024, 1024), dtype=out.dtype)
        pad[:out.shape[0], :out.shape[1]] = out
        return pad
    return out[:1024, :1024]


def _aumentar(img, lab, rng):
    z = float(rng.uniform(0.75, 1.35))
    n = int(min(1024, max(64, round(1024.0 / z))))
    y0 = int(rng.integers(0, 1024 - n + 1))
    x0 = int(rng.integers(0, 1024 - n + 1))
    sub = img[y0:y0 + n, x0:x0 + n].astype(np.float32)
    subl = lab[y0:y0 + n, x0:x0 + n].astype(np.float32)
    im2 = _ajustar1024(sub, order=1)
    la2 = _ajustar1024(subl, order=0) > 0.5
    im2 = np.clip(np.rint(im2), 0, 255).astype(np.uint8)
    return im2, la2.astype(bool)


def _muestrear(img, lab, rng):
    f = _rasgos(normalize(img))
    idx = rng.choice(lab.size, size=min(PIXELES_POR_IMAGEN, lab.size), replace=False)
    return f.reshape(-1, f.shape[-1])[idx], np.asarray(lab).reshape(-1)[idx]


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(SEMILLA)
        xs, ys = [], []
        for r in ent.regions:
            img, lab = ent.image(r["roi"], VISTA), ent.label(r["roi"])
            x, y = _muestrear(img, lab, rng)
            xs.append(x)
            ys.append(y)
            for _ in range(AUG):
                img2, lab2 = _aumentar(img, lab, rng)
                x, y = _muestrear(img2, lab2, rng)
                xs.append(x)
                ys.append(y)
        X, y = np.concatenate(xs), np.concatenate(ys)
        self.bosque = RandomForestClassifier(n_estimators=N_ESTIMADORES, max_depth=MAX_DEPTH,
                                             min_samples_leaf=MIN_SAMPLES_LEAF, class_weight="balanced",
                                             n_jobs=-1, random_state=SEMILLA).fit(X, y)
        self.pos = int(np.flatnonzero(self.bosque.classes_)[0]) if len(self.bosque.classes_) > 1 else None

    def decidir(self, replay):
        obs = replay.request(VISTA)
        feats = _rasgos(normalize(obs.image))
        f = feats.reshape(-1, feats.shape[-1])
        if f.shape[0] > SUBMUESTRA_PREDICCION:
            f = f[np.random.default_rng(SEMILLA + 1).choice(f.shape[0], size=SUBMUESTRA_PREDICCION, replace=False)]
        p = self.bosque.predict_proba(f)[:, self.pos] if self.pos is not None else np.zeros(f.shape[0])
        frac = float(np.mean(p > 0.5))
        return {"fraction": float(np.clip(frac, 0, 1)), "accept": True, "risk": float(np.mean(4 * p * (1 - p)))}

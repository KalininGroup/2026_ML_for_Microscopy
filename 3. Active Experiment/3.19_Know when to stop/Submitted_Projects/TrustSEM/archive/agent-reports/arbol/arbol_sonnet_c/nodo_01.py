"""Nodo C6: puerta por imagen con regla aprendida en entrenamiento (recta delta ~ ruido relativo)."""
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import RandomForestClassifier

from reliable_sem.core import normalize
import importlib.util, os

# Reutiliza los rasgos de la base A2 copiando funciones esenciales (sin tocar el archivo).
from scipy.ndimage import maximum_filter, minimum_filter

BINS = 256
SEM = 12345
PIX = 8000
SUB = 100000


def _rango01(ch):
    h, edges = np.histogram(ch, bins=BINS)
    cdf = np.cumsum(h).astype(np.float64)
    cdf /= max(cdf[-1], 1.0)
    idx = np.clip(np.searchsorted(edges, ch, side="right") - 1, 0, BINS - 1)
    return cdf[idx].astype(np.float32)


def _vl(a, s):
    m, m2 = gaussian_filter(a, s), gaussian_filter(a * a, s)
    return np.maximum(m2 - m * m, 0.0) ** 0.5


def _rasgos(a):
    fs = [a] + [gaussian_filter(a, s) for s in (1.0, 2.0, 4.0, 8.0)]
    for s in (1.0, 3.0):
        gy, gx = np.gradient(gaussian_filter(a, s))
        fs.append(np.hypot(gx, gy))
    fs += [gaussian_filter(a, 2.0, order=o) for o in ((2, 0), (1, 1), (0, 2))]
    fs += [a - gaussian_filter(a, 1.0), _vl(a, 2.0), _vl(a, 4.0),
           maximum_filter(a, size=5) - minimum_filter(a, size=5)]
    return np.stack([_rango01(c) for c in fs], axis=-1)


def _muestra(img, lab, rng):
    f = _rasgos(normalize(img))
    idx = rng.choice(lab.size, size=min(PIX, lab.size), replace=False)
    return f.reshape(-1, f.shape[-1])[idx], np.asarray(lab).reshape(-1)[idx]


def _bosque(xs, ys, n=120):
    X, y = np.concatenate(xs), np.concatenate(ys)
    b = RandomForestClassifier(n_estimators=n, max_depth=16, min_samples_leaf=30, class_weight="balanced",
                               n_jobs=-1, random_state=SEM).fit(X, y)
    pos = int(np.flatnonzero(b.classes_)[0]) if len(b.classes_) > 1 else None
    return b, pos


def _frac(modelo, img):
    b, pos = modelo
    f = _rasgos(normalize(img)).reshape(-1, 14)
    if f.shape[0] > SUB:
        f = f[np.random.default_rng(SEM + 1).choice(f.shape[0], size=SUB, replace=False)]
    p = b.predict_proba(f)[:, pos] if pos is not None else np.zeros(f.shape[0])
    return float(np.mean(p > 0.5))


def ruido(img):
    a = normalize(img).astype(np.float64)
    r = a - gaussian_filter(a, 1.0)
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(SEM)
        R = ent.regions
        datos = {}
        for r in R:
            for v in ("bse_low", "bse_high"):
                datos[(r["roi"], v)] = _muestra(ent.image(r["roi"], v), ent.label(r["roi"]), rng)
        self.m = {v: _bosque([datos[(r["roi"], v)][0] for r in R], [datos[(r["roi"], v)][1] for r in R]) for v in ("bse_low", "bse_high")}
        # deltas en entrenamiento por dejar-una-región-fuera (o entre muestras si hay >= 2)
        esp = ent.especimenes()
        grupos = [(tr, va) for _, tr, va in ent.pliegues_internos()] if len(esp) >= 2 else \
                 [([x for x in R if x is not r], [r]) for r in R]
        S, D = [], []
        for tr, va in grupos:
            mm = {v: _bosque([datos[(r["roi"], v)][0] for r in tr], [datos[(r["roi"], v)][1] for r in tr], n=40)
                  for v in ("bse_low", "bse_high")}
            for r in va:
                ver = float(ent.label(r["roi"]).mean())
                el = abs(_frac(mm["bse_low"], ent.image(r["roi"], "bse_low")) - ver) * 100
                eh = abs(_frac(mm["bse_high"], ent.image(r["roi"], "bse_high")) - ver) * 100
                S.append(ruido(ent.image(r["roi"], "bse_low"))); D.append(eh - el)
        S, D = np.array(S), np.array(D)
        self.b, self.a = np.polyfit(S, D, 1) if np.ptp(S) > 1e-9 else (0.0, D.mean())
        self.S, self.D = S, D

    def decidir(self, replay):
        low = replay.request("bse_low")
        s = ruido(low.image)
        pedir = (self.a + self.b * s) < 0
        if pedir:
            fr = _frac(self.m["bse_high"], replay.request("bse_high").image)
        else:
            fr = _frac(self.m["bse_low"], low.image)
        return {"fraction": fr, "accept": True, "risk": s}

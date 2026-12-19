"""Candidato MiMo2 (dispersión entre árboles): base B + riesgo = dispersión de la FRACCIÓN entre árboles.

Señal S9 de PREREGISTRO.md (declarada antes de calcular):
  para cada árbol t del bosque, f_t = media de la probabilidad de clase carburo sobre 100k píxeles de la imagen;
  risk = desviación típica de {f_t}. Incertidumbre de la MEDIDA agregada, no de cada píxel de frontera
  (distinta de la ambigüedad por píxel 4p(1-p), refutada).

Medida: fracción = media de p>0,5 sobre los píxeles de bse_low (mismo bosque que claude_code_r2, sin datos extra).
Política: pide bse_low; acepta si risk <= 0.01 (los árboles no discrepan en más de 1 pp sobre la fracción;
umbral fijo a priori, no se ajusta contra errores). Si no, abstención (o pedir otra vista si hay presupuesto).
Sin fuga: fit() solo usa `entrenamiento`; decidir() solo usa replay.request("bse_low").
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier

from reliable_sem.core import normalize

UMBRAL_ACEPTAR = 0.01

SUBMUESTRA = 100000
N_ESTIMADORES, MAX_DEPTH, MIN_SAMPLES_LEAF, BINS_RANGO = 120, 16, 30, 256
SEMILLA = 12345
VISTA = "bse_low"
PIXELES_POR_IMAGEN = 8000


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


def _muestrear(img, lab, rng):
    f = _rasgos(normalize(img))
    idx = rng.choice(lab.size, size=min(PIXELES_POR_IMAGEN, lab.size), replace=False)
    return f.reshape(-1, f.shape[-1])[idx], np.asarray(lab).reshape(-1)[idx]


def _dispersion(bosque, pos, f):
    idx = np.random.default_rng(SEMILLA + 2).choice(f.shape[0], size=min(SUBMUESTRA, f.shape[0]), replace=False)
    fm = f[idx]
    fts = []
    for t in bosque.estimators_:
        tc = list(t.classes_)
        it = tc.index(pos) if pos in tc else None
        pt = t.predict_proba(fm)[:, it] if it is not None else np.zeros(fm.shape[0])
        fts.append(float(pt.mean()))
    return float(np.std(fts))


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(SEMILLA)
        xs, ys = [], []
        for r in ent.regions:
            x, y = _muestrear(ent.image(r["roi"], VISTA), ent.label(r["roi"]), rng)
            xs.append(x)
            ys.append(y)
        X, y = np.concatenate(xs), np.concatenate(ys)
        self.bosque = RandomForestClassifier(n_estimators=N_ESTIMADORES, max_depth=MAX_DEPTH,
                                             min_samples_leaf=MIN_SAMPLES_LEAF, class_weight="balanced",
                                             n_jobs=-1, random_state=SEMILLA).fit(X, y)
        self.pos = int(np.flatnonzero(self.bosque.classes_)[0]) if len(self.bosque.classes_) > 1 else None

    def decidir(self, replay):
        obs = replay.request(VISTA).image
        fs = _rasgos(normalize(obs))
        f = fs.reshape(-1, fs.shape[-1])
        p = self.bosque.predict_proba(f)[:, self.pos] if self.pos is not None else np.zeros(f.shape[0])
        frac = float(np.mean(p > 0.5))
        risk = _dispersion(self.bosque, self.pos, f)
        return {"fraction": frac, "accept": bool(risk <= UMBRAL_ACEPTAR), "risk": risk}

"""Segmentación NO supervisada por imagen (GMM K=2, covariancia completa); B solo elige el grupo carburo.

Por imagen: mezcla de gaussianas K=2 con covariancia FULL sobre 6 rasgos de
intensidad/textura en bruto (blur 1/2/4/8 + var_local 2/4). La covariancia
completa modela la correlación brillo-textura que separa las fases (carburo
brillante+liso vs matriz oscura+texturada); un GMM diagonal la ignora y en AsCast
recogía la masa carburo en defecto. El bosque B (idéntico a B: rasgos de rango
intra-imagen) solo decide qué componente es carburo: el de mayor probabilidad
media. Fracción = masa posterior blanda de ese componente. 1 sola vista `bse_low`.
Sin puertas de riesgo (refutadas): accept=True, risk=0.
Sin fuga: fit() solo usa `entrenamiento`; decidir() solo usa replay.request("bse_low").
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.mixture import GaussianMixture

from reliable_sem.core import normalize

N_ESTIMADORES, MAX_DEPTH, MIN_SAMPLES_LEAF, BINS_RANGO = 120, 16, 30, 256
SEMILLA = 12345
VISTA = "bse_low"
PIXELES_POR_IMAGEN = 8000
K_COMPONENTES = 2
MUESTRAS_GMM = 30000
MUESTRAS_EVAL = 100000


def _rango01(ch):
    h, edges = np.histogram(ch, bins=BINS_RANGO)
    cdf = np.cumsum(h).astype(np.float64)
    cdf /= max(cdf[-1], 1.0)
    idx = np.clip(np.searchsorted(edges, ch, side="right") - 1, 0, BINS_RANGO - 1)
    return cdf[idx].astype(np.float32)


def _var_local(a, s):
    m, m2 = gaussian_filter(a, s), gaussian_filter(a * a, s)
    return np.maximum(m2 - m * m, 0.0) ** 0.5


def _canales(a):
    fs = [a] + [gaussian_filter(a, s) for s in (1.0, 2.0, 4.0, 8.0)]
    for s in (1.0, 3.0):
        gy, gx = np.gradient(gaussian_filter(a, s))
        fs.append(np.hypot(gx, gy))
    fs += [gaussian_filter(a, 2.0, order=o) for o in ((2, 0), (1, 1), (0, 2))]
    fs += [a - gaussian_filter(a, 1.0), _var_local(a, 2.0), _var_local(a, 4.0),
           maximum_filter(a, size=5) - minimum_filter(a, size=5)]
    return fs


def _rasgos_rango(a):
    return np.stack([_rango01(c) for c in _canales(a)], axis=-1)


def _muestrear(img, lab, rng):
    f = _rasgos_rango(normalize(img))
    idx = rng.choice(lab.size, size=min(PIXELES_POR_IMAGEN, lab.size), replace=False)
    return f.reshape(-1, f.shape[-1])[idx], np.asarray(lab).reshape(-1)[idx]


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(SEMILLA)
        xs, ys = [], []
        for r in ent.regions:
            x, y = _muestrear(ent.image(r["roi"], VISTA), ent.label(r["roi"]), rng)
            xs.append(x)
            ys.append(y)
        self.media = float(np.mean([ent.label(r["roi"]).mean() for r in ent.regions]))
        X, y = np.concatenate(xs), np.concatenate(ys)
        self.bosque = RandomForestClassifier(
            n_estimators=N_ESTIMADORES, max_depth=MAX_DEPTH,
            min_samples_leaf=MIN_SAMPLES_LEAF, class_weight="balanced",
            n_jobs=-1, random_state=SEMILLA).fit(X, y)
        self.pos = int(np.flatnonzero(self.bosque.classes_)[0]) if len(self.bosque.classes_) > 1 else None

    def decidir(self, replay):
        obs = replay.request(VISTA)
        if self.pos is None:
            return {"fraction": self.media, "accept": True, "risk": 0.0}
        chs = _canales(normalize(obs.image))
        f_r = np.stack([_rango01(c) for c in chs], axis=-1)
        f_b = np.stack([np.asarray(chs[i], dtype=np.float32) for i in (1, 2, 3, 4, 11, 12)], axis=-1)
        rng = np.random.default_rng(SEMILLA + 1)
        n = f_r.shape[0] * f_r.shape[1]
        idx = rng.choice(n, size=min(MUESTRAS_EVAL, n), replace=False)
        ev_r = np.ascontiguousarray(f_r.reshape(-1, f_r.shape[-1])[idx], dtype=np.float64)
        ev_b = np.ascontiguousarray(f_b.reshape(-1, f_b.shape[-1])[idx], dtype=np.float64)
        idx_g = rng.choice(ev_b.shape[0], size=min(MUESTRAS_GMM, ev_b.shape[0]), replace=False)
        p = self.bosque.predict_proba(ev_r)[:, self.pos]
        gmm = GaussianMixture(n_components=K_COMPONENTES, covariance_type="full",
                              n_init=3, max_iter=200, reg_covar=1e-4,
                              random_state=SEMILLA).fit(ev_b[idx_g])
        post = gmm.predict_proba(ev_b)
        mp = (post * p[:, None]).sum(axis=0) / np.maximum(post.sum(axis=0), 1e-9)
        k_carb = int(np.argmax(mp))
        frac = float(post[:, k_carb].mean())
        return {"fraction": float(np.clip(frac, 0.0, 1.0)), "accept": True, "risk": 0.0}

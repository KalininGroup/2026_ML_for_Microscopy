# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Candidate R2 (Claude Code): type-B estimator + extra data from the full dataset + optional shrinkage.

Base: the multiscale pixel classifier of MiMo's candidate B (within-image rank features,
balanced random forest, decision boundary 0.5), reused with attribution (borradores/mimo/candidato_mimo.py).
What is new, with switches so that each improvement can be ATTRIBUTED (one variable per experiment):
  EXTRA=1  adds BSE images taken under OTHER conditions (other microscopes and voltages) of the training
           specimens, via entrenamiento.extra (the bench blocks the held-out specimen).
  SHRINK=w blends the fraction with the training mean: f' = w*f + (1-w)*media (w=1: no blending).
Hypothesis (not a result): training on more acquisition variety reduces the drift between specimens.
No leakage: fit() only uses `entrenamiento`; decidir() only uses replay.request("bse_low").
"""
import os

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier

from reliable_sem.core import normalize

EXTRA = os.environ.get("EXTRA", "1") == "1"
SHRINK = float(os.environ.get("SHRINK", "1.0"))
EXTRA_SEM = os.environ.get("EXTRA_SEM", "")  # e.g. "Helios NanoLab": only that microscope (other voltages and magnifications)
IMAGENES_EXTRA_POR_ESPECIMEN = 30
PIXELES_POR_IMAGEN = 8000
SUBMUESTRA_PREDICCION = 100000
N_ESTIMADORES, MAX_DEPTH, MIN_SAMPLES_LEAF, BINS_RANGO = 120, 16, 30, 256
SEMILLA = int(os.environ.get("SEED", "12345"))   # vary only to measure the variance between seeds
VISTA = os.environ.get("VISTA", "bse_low")        # "bse_high": direct test of whether the expensive view helps B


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


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(SEMILLA)
        xs, ys = [], []
        for r in ent.regions:
            x, y = _muestrear(ent.image(r["roi"], VISTA), ent.label(r["roi"]), rng)
            xs.append(x); ys.append(y)
        self.media = float(np.mean([ent.label(r["roi"]).mean() for r in ent.regions]))
        self.n_extra = 0
        if EXTRA and getattr(ent, "extra", None) is not None:
            for esp in ent.especimenes():
                cand = [f for f in ent.extra.filas(detector="BSE") if f["sample"] == esp and (not EXTRA_SEM or f["sem"] == EXTRA_SEM)]
                cand.sort(key=lambda f: int(f["id"]))
                orden = np.random.default_rng(SEMILLA + 7).permutation(len(cand))
                for k in orden[:IMAGENES_EXTRA_POR_ESPECIMEN]:
                    img, lab = ent.extra.cargar(cand[k]["id"], lado=1024)
                    x, y = _muestrear(img, lab, rng)
                    xs.append(x); ys.append(y); self.n_extra += 1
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
        frac = float(np.clip(SHRINK * frac + (1 - SHRINK) * self.media, 0, 1))
        return {"fraction": frac, "accept": True, "risk": float(np.mean(4 * p * (1 - p)))}

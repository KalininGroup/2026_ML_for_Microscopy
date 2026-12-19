"""A-gpt-02: único cambio sobre nodo_01, media de probabilidades.

Rasgos y parámetros de claude_code_r2.py, base atribuida al candidato B de MiMo.
Sin datos extra, sin contracción; solo bse_low. Semilla fija, no seleccionada.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier
from reliable_sem.core import normalize


def _rango01(ch):
    h, edges = np.histogram(ch, bins=256)
    cdf = np.cumsum(h).astype(np.float64)
    cdf /= max(cdf[-1], 1.0)
    idx = np.clip(np.searchsorted(edges, ch, side="right") - 1, 0, 255)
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


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(12345)
        xs, ys = [], []
        for r in ent.regions:
            lab = ent.label(r["roi"])
            f = _rasgos(normalize(ent.image(r["roi"], "bse_low")))
            idx = rng.choice(lab.size, size=min(8000, lab.size), replace=False)
            xs.append(f.reshape(-1, f.shape[-1])[idx])
            ys.append(np.asarray(lab).reshape(-1)[idx])
        self.bosque = RandomForestClassifier(
            n_estimators=120, max_depth=16, min_samples_leaf=30,
            class_weight=None, n_jobs=-1, random_state=12345
        ).fit(np.concatenate(xs), np.concatenate(ys))
        self.pos = int(np.flatnonzero(self.bosque.classes_)[0]) if len(self.bosque.classes_) > 1 else None

    def decidir(self, replay):
        feats = _rasgos(normalize(replay.request("bse_low").image))
        f = feats.reshape(-1, feats.shape[-1])
        if f.shape[0] > 100000:
            f = f[np.random.default_rng(12346).choice(f.shape[0], size=100000, replace=False)]
        p = self.bosque.predict_proba(f)[:, self.pos] if self.pos is not None else np.zeros(f.shape[0])
        return {"fraction": float(np.mean(p)), "accept": True,
                "risk": float(np.mean(4 * p * (1 - p)))}

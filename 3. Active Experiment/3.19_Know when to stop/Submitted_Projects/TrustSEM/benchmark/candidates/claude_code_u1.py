# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""U1 (PROTOCOL-UNION.md): base + local features without rank normalization (NVIDIA, round 3) + 8 global histogram features (Fable, round 3)."""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier

os.environ["EXTRA"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_code_r2 as b


def _locales(a):
    return np.stack([a, gaussian_filter(a, 2.0), b._var_local(a, 2.0), b._var_local(a, 4.0),
                     maximum_filter(a, size=5) - minimum_filter(a, size=5)], axis=-1)


def _globales(a):
    """Quantiles, skewness, dark fraction and Otsu separability of the smoothed image (Fable's code)."""
    s = gaussian_filter(np.asarray(a, dtype=np.float64), 2.0).ravel()
    q = np.quantile(s, [0.10, 0.25, 0.50, 0.75, 0.90])
    mu, sd = s.mean(), s.std()
    asim = float(np.mean(((s - mu) / sd) ** 3)) if sd > 0 else 0.0
    h, edges = np.histogram(s, bins=256)
    p = h.astype(np.float64) / max(h.sum(), 1)
    c = 0.5 * (edges[:-1] + edges[1:])
    w0, m0 = np.cumsum(p), np.cumsum(p * c)
    mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        entre = (mt * w0 - m0) ** 2 / (w0 * (1.0 - w0))
    entre[~np.isfinite(entre)] = 0.0
    k = int(np.argmax(entre))
    var_t = float(np.sum(p * (c - mt) ** 2))
    eta = float(entre[k] / var_t) if var_t > 0 else 0.0
    return np.array(list(q) + [asim, float(w0[k]), eta], dtype=np.float32)


def _todo(img):
    a = b.normalize(img)
    f = np.concatenate([b._rasgos(a), _locales(a)], axis=-1)
    f = f.reshape(-1, f.shape[-1])
    return np.concatenate([f, np.broadcast_to(_globales(a), (f.shape[0], 8))], axis=1).astype(np.float32)


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(b.SEMILLA)
        xs, ys = [], []
        for r in ent.regions:
            lab = np.asarray(ent.label(r["roi"])).reshape(-1)
            f = _todo(ent.image(r["roi"], "bse_low"))
            idx = rng.choice(lab.size, size=b.PIXELES_POR_IMAGEN, replace=False)
            xs.append(f[idx]); ys.append(lab[idx])
        self.bosque = RandomForestClassifier(n_estimators=b.N_ESTIMADORES, max_depth=b.MAX_DEPTH,
                                             min_samples_leaf=b.MIN_SAMPLES_LEAF, class_weight="balanced",
                                             n_jobs=-1, random_state=b.SEMILLA).fit(np.concatenate(xs), np.concatenate(ys))

    def decidir(self, replay):
        f = _todo(replay.request("bse_low").image)
        f = f[np.random.default_rng(b.SEMILLA + 1).choice(f.shape[0], size=b.SUBMUESTRA_PREDICCION, replace=False)]
        p = self.bosque.predict_proba(f)[:, 1]
        return {"fraction": float(np.mean(p > 0.5)), "accept": True, "risk": float(np.mean(4 * p * (1 - p)))}

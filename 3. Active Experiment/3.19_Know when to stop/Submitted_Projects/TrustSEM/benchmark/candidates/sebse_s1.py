# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""A10: random forest with 14 features from bse_low + 14 from se_low registered by gradient correlation. See ../PREREGISTRO-CAMINOS.md."""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift
from sklearn.ensemble import RandomForestClassifier

os.environ["EXTRA"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_code_r2 as b


def _grad(a):
    gy, gx = np.gradient(gaussian_filter(b.normalize(a), 2.0))
    g = np.hypot(gx, gy)
    return g - g.mean()


def registrar(se, bse, maximo=20):
    fa, fb = np.fft.fft2(_grad(bse)), np.fft.fft2(_grad(se))
    c = np.fft.ifft2(fa * np.conj(fb)).real
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    dy = dy - c.shape[0] if dy > c.shape[0] // 2 else dy
    dx = dx - c.shape[1] if dx > c.shape[1] // 2 else dx
    if abs(dy) > maximo or abs(dx) > maximo:
        dy = dx = 0
    return nd_shift(np.asarray(se, dtype=float), (dy, dx), order=0, mode="nearest")


def _rasgos2(bse, se):
    return np.concatenate([b._rasgos(b.normalize(bse)), b._rasgos(b.normalize(registrar(se, bse)))], axis=-1)


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(b.SEMILLA)
        xs, ys = [], []
        for r in ent.regions:
            f = _rasgos2(ent.image(r["roi"], "bse_low"), ent.image(r["roi"], "se_low"))
            lab = np.asarray(ent.label(r["roi"]))
            idx = rng.choice(lab.size, size=min(b.PIXELES_POR_IMAGEN, lab.size), replace=False)
            xs.append(f.reshape(-1, f.shape[-1])[idx]); ys.append(lab.reshape(-1)[idx])
        self.bosque = RandomForestClassifier(n_estimators=b.N_ESTIMADORES, max_depth=b.MAX_DEPTH, min_samples_leaf=b.MIN_SAMPLES_LEAF,
                                             class_weight="balanced", n_jobs=-1, random_state=b.SEMILLA).fit(np.concatenate(xs), np.concatenate(ys))
        self.pos = int(np.flatnonzero(self.bosque.classes_)[0]) if len(self.bosque.classes_) > 1 else None

    def decidir(self, replay):
        f = _rasgos2(replay.request("bse_low").image, replay.request("se_low").image)
        f = f.reshape(-1, f.shape[-1])
        if f.shape[0] > b.SUBMUESTRA_PREDICCION:
            f = f[np.random.default_rng(b.SEMILLA + 1).choice(f.shape[0], size=b.SUBMUESTRA_PREDICCION, replace=False)]
        p = self.bosque.predict_proba(f)[:, self.pos]
        return {"fraction": float(np.mean(p > 0.5)), "accept": True, "risk": float(np.mean(4 * p * (1 - p)))}

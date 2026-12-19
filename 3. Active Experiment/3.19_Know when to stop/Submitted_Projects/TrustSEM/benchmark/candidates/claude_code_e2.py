# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""E2 (fixed in advance in a written protocol): B on bse_low + Saerens prevalence correction (EM), with no test labels."""
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_code_r2 as b


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(b.SEMILLA)
        xs, ys = [], []
        for r in ent.regions:
            x, y = b._muestrear(ent.image(r["roi"], "bse_low"), ent.label(r["roi"]), rng)
            xs.append(x); ys.append(y)
        X, y = np.concatenate(xs), np.concatenate(ys).astype(bool)
        self.bosque = RandomForestClassifier(n_estimators=b.N_ESTIMADORES, max_depth=b.MAX_DEPTH,
                                             min_samples_leaf=b.MIN_SAMPLES_LEAF, class_weight="balanced",
                                             n_jobs=-1, random_state=b.SEMILLA, oob_score=True).fit(X, y)
        p = self.bosque.oob_decision_function_[:, 1]
        peso = np.where(y, 0.5 / y.mean(), 0.5 / (1 - y.mean()))  # calibrated under a 50/50 prior
        self.cal = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p, y, sample_weight=peso)

    def decidir(self, replay):
        obs = replay.request("bse_low")
        f = b._rasgos(b.normalize(obs.image))
        f = f.reshape(-1, f.shape[-1])
        i = np.random.default_rng(b.SEMILLA + 1).choice(f.shape[0], size=b.SUBMUESTRA_PREDICCION, replace=False)
        p = self.cal.predict(self.bosque.predict_proba(f[i])[:, 1])
        pi = 0.5
        for _ in range(500):
            q = pi * p / (pi * p + (1 - pi) * (1 - p))
            nuevo = float(q.mean())
            if abs(nuevo - pi) < 1e-6:
                break
            pi = nuevo
        return {"fraction": float(np.clip(nuevo, 0, 1)), "accept": True, "risk": float(np.mean(4 * p * (1 - p)))}

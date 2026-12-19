# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""B with SE+BSE (fixed in advance in the written protocol PROTOCOL-SE-BSE.md): features from `bse_low` and `se_low` concatenated.
Same random forest, seed and decision boundary as B; no extra data. Cost: the two cheap views.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_code_r2 as b

VISTAS = ("bse_low", "se_low")


def _rasgos(imagenes):
    return np.concatenate([b._rasgos(b.normalize(i)) for i in imagenes], axis=-1)


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(b.SEMILLA)
        xs, ys = [], []
        for r in ent.regions:
            f = _rasgos([ent.image(r["roi"], v) for v in VISTAS])
            lab = np.asarray(ent.label(r["roi"])).reshape(-1)
            i = rng.choice(lab.size, size=b.PIXELES_POR_IMAGEN, replace=False)
            xs.append(f.reshape(-1, f.shape[-1])[i]); ys.append(lab[i])
        self.bosque = RandomForestClassifier(n_estimators=b.N_ESTIMADORES, max_depth=b.MAX_DEPTH,
                                             min_samples_leaf=b.MIN_SAMPLES_LEAF, class_weight="balanced",
                                             n_jobs=-1, random_state=b.SEMILLA).fit(np.concatenate(xs), np.concatenate(ys))

    def decidir(self, replay):
        f = _rasgos([replay.request(v).image for v in VISTAS])
        f = f.reshape(-1, f.shape[-1])
        i = np.random.default_rng(b.SEMILLA + 1).choice(f.shape[0], size=b.SUBMUESTRA_PREDICCION, replace=False)
        p = self.bosque.predict_proba(f[i])[:, 1]
        return {"fraction": float(np.mean(p > 0.5)), "accept": True, "risk": float(np.mean(4 * p * (1 - p)))}

# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Reconstruction (by Claude) of MiMo's run 2 (borradores/mimo_c_nosup), to verify its 12.01 pp.
Per-image GMM with K=2 on raw smoothed intensity and local variance; B's random forest only picks the carbide cluster.
SEED changes the random forest, the sampling and the GMM.
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.mixture import GaussianMixture

os.environ["EXTRA"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_code_r2 as b

SEMILLA = int(os.environ.get("SEED", "12345"))
b.SEMILLA = SEMILLA


def _brutos(a):
    fs = [gaussian_filter(a, s) for s in (1.0, 2.0, 4.0, 8.0)] + [b._var_local(a, 2.0), b._var_local(a, 4.0)]
    return np.stack(fs, axis=-1)


class Metodo(b.Metodo):
    def decidir(self, replay):
        a = b.normalize(replay.request("bse_low").image)
        fr = b._rasgos(a); fr = fr.reshape(-1, fr.shape[-1])
        fb = _brutos(a); fb = fb.reshape(-1, fb.shape[-1])
        rng = np.random.default_rng(SEMILLA + 1)
        i = rng.choice(fr.shape[0], size=100000, replace=False)
        ev_r, ev_b = np.ascontiguousarray(fr[i], float), np.ascontiguousarray(fb[i], float)
        g = rng.choice(100000, size=30000, replace=False)
        p = self.bosque.predict_proba(ev_r)[:, self.pos]
        gmm = GaussianMixture(2, covariance_type="diag", n_init=3, max_iter=200, reg_covar=1e-4,
                              random_state=SEMILLA).fit(ev_b[g])
        post = gmm.predict_proba(ev_b)
        k = int(np.argmax((post * p[:, None]).sum(0) / np.maximum(post.sum(0), 1e-9)))
        return {"fraction": float(np.clip(post[:, k].mean(), 0, 1)), "accept": True, "risk": 0.0}

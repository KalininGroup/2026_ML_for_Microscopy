"""How far is the fast model from the camera images? Columns that we draw ourselves, so the true values are known.
Source of the error model in colfit.py (SIG_C, SIG_LOGR, SIG_R_ABS)."""
import numpy as np

from colfit import Forward, acquire, candidate_pool, sigma

f = Forward()
from mlm3.column_oracle.identifiability import NominalModel  # noqa: E402  (colfit puts the kit on the path)

rng = np.random.default_rng(0)
pool, sim = candidate_pool(), NominalModel("L1")
for trial in range(3):                            # the drawing, then two random columns
    x = f.x0 + f.prior * np.clip(rng.normal(size=len(f.x0)), -2.5, 2.5) * (trial > 0)
    sim.set_params(dict(zip(f.keys, x)))
    design = [pool[i] for i in rng.choice(len(pool), 40, replace=False)]
    got = [acquire(sim, s) for s in design]
    y, ok, nray = (np.array([g[j] for g in got]) for j in range(3))
    r = y - f.predict_all(x, design)
    for name, m in (("1e6 rays", ok & (nray > 1e5)), ("8192 rays", ok & (nray < 1e5))):
        if m.any():
            w = r[m] / sigma(y[m, 2], nray[m])
            print("column %d, %s, %d images: centre rms %.1f um, log radius mean %.4f rms %.4f, error / assumed sigma rms "
                  "%.2f max %.1f" % (trial, name, m.sum(), 1e6 * np.sqrt((r[m, :2] ** 2).mean()), r[m, 2].mean(),
                                     np.sqrt((r[m, 2] ** 2).mean()), np.sqrt((w ** 2).mean()), np.abs(w).max()), flush=True)

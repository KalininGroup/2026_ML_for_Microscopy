"""Simple baseline: one linear least-squares step from the design drawing, on the same 60 images as our fit.

    python linear_step.py 201 202 203 204 205 206       # needs results/features_chosen60_seed*.npz

This is the accelerator recipe without iterations: sensitivity matrix at the drawing, prior, robust weights.
"""
import json
import sys

import numpy as np

from colfit import ParallelModel, sigma
from run import load_design, submission

if __name__ == "__main__":
    from mlm3.column_oracle import ColumnOracle
    from mlm3.column_oracle.score import score
    design = load_design("chosen60")
    pm = ParallelModel(4)
    p = len(pm.x0)
    y0, J = pm.predict(pm.x0, design), pm.jacobian(pm.x0, design)
    out = {}
    for seed in map(int, sys.argv[1:]):
        d = np.load("results/features_chosen60_seed%d.npz" % seed)
        m = d["ok"] & np.isfinite(y0).all(1) & np.isfinite(J).all((1, 2))
        sg = sigma(d["y"][:, 2], d["nray"])[m]
        r, A = ((d["y"][m] - y0[m]) / sg).ravel(), (J[m] / sg[:, :, None]).reshape(-1, p)
        w = np.ones(len(r))
        for _ in range(50):                        # Huber weights, with the scale taken from the residuals
            t = np.linalg.solve((A * w[:, None]).T @ A + np.eye(p), (A * w[:, None]).T @ r)
            q = np.abs(r - A @ t)
            k = max(1.0, 1.48 * np.median(q))
            w = np.minimum(1, 3 * k / np.maximum(q, 1e-9)) / k ** 2
        C = np.linalg.inv((A * w[:, None]).T @ A + np.eye(p))
        t = np.clip(t, -2.6, 2.6)
        col = ColumnOracle("L1", seed)             # the truth is read only here, to score
        truth = col.truth()
        e = t - (np.array([truth[el][k_] for el, k_ in pm.keys]) - pm.x0) / pm.prior
        s = score(submission(pm, pm.x0 + t * pm.prior, C * np.outer(pm.prior, pm.prior), seed, 60), truth, col.public_nominal)
        out[seed] = dict(total=s["total"], err_over_prior=e.tolist())
        print("seed %d: score %.4f, median |error| %.3f prior sigma" % (seed, s["total"], np.median(np.abs(e))), flush=True)
    json.dump(out, open("results/linear_step.json", "w"), indent=1)
    pm.close()

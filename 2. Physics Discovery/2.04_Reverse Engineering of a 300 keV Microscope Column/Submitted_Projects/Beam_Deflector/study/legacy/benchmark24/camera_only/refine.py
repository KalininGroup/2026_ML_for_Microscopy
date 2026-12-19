"""Bundle estimator using four rim-interior rays that match the aperture's second moments."""
import numpy as np
import fit, moments
from design import estimate
from problem import problem

def vector(p):
    return np.array([p[e][k] for e, k in fit.params])

def bundle(nom, obs, initial, steps=4, mode='radius', lo=0.00035, rel=0.0015, C2=1.0, binning=4):
    mu, sd, f, jac, physical = problem(nom, obs, 'full')
    q = (vector(initial)[:, 0] - mu) / sd
    target = np.array([r[4:7] for r in obs])
    sig = np.hypot(lo, rel * target[:, 2])
    sig = np.column_stack([sig, sig, np.hypot(lo, rel * target[:, 2])])
    if mode == 'finite':
        sig[:, 2] = 1000000000000.0

    def residual(q, which=None):
        X = physical(q)
        pred = np.zeros_like(target)
        for j, (i, b, d, a, *_) in enumerate(obs):
            if which is not None and (not (i == which or (d and d + 3 == which))):
                continue
            pred[j] = moments.predict(i, b, d, a, X, C2, binning)
        return ((pred - target) / sig).reshape(-1)
    for _ in range(steps):
        z = residual(q)
        h = 0.001
        J = np.stack([(residual(q + h * v, j // 3) - residual(q - h * v, j // 3)) / (2 * h) for j, v in enumerate(np.eye(len(q)))], axis=1)
        w = 1 / (1 + (z / 2.0) ** 2)
        C = np.linalg.inv(J.T @ (w[:, None] * J) + np.eye(len(q)))
        dq = -C @ (J.T @ (w * z) + q)
        q = np.clip(q + dq, -2.5, 2.5)
    return (estimate(q, mu, sd, C), np.sqrt(np.mean(residual(q) ** 2)), len(obs))

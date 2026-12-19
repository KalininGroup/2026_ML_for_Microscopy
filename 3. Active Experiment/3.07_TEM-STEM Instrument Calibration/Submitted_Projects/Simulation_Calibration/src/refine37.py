"""Poisson Fisher scoring of the joint TEM geometry and coherence envelopes."""

import numpy as np
from optics import Optics, LIMITS, spread
from scipy.optimize import lsq_linear


def refine(images, initial, profile):
    if (
        images.shape != (5, 224, 224)
        or not np.isfinite(images).all()
        or images.min() < 0
        or np.any(images.std(axis=(1, 2)) == 0)
    ):
        raise ValueError("Invalid TEM stack")
    obs = images.astype(float)
    means = obs.mean(axis=(1, 2), keepdims=True)
    lo, hi = np.array(
        [LIMITS[k]["allowed"] for k in ("CsUnc", "Cc", "dE", "convTEM", "magCal")]
    ).T
    low, high = [
        np.array([v[0], spread(v[1], v[2], profile) ** 2, v[3] ** 2, v[4]])
        for v in (lo, hi)
    ]
    x = np.asarray(initial, dtype=float).copy()
    if x.shape != (4,) or not np.isfinite(x).all() or min(x) <= 0:
        raise ValueError("Invalid optical parameters")
    x[1:3] **= 2
    if np.any(x < low - 1e-8) or np.any(x > high + 1e-8):
        raise ValueError("Initial estimate outside permitted ranges")
    x = np.clip(x, low, high)

    def physical(v):
        return np.array([v[0], np.sqrt(v[1]), np.sqrt(v[2])])

    def deviance(pred):
        return float(np.sum(pred - obs * np.log(pred)))

    model = Optics(x[3])
    pred = means * model.render(physical(x))
    start = deviance(pred)
    steps = [1e-5, 0.05, 1e-6, 3e-5]
    for iteration in range(5):
        columns = []
        for j, h in enumerate(steps):
            z = x.copy()
            z[j] += h if x[j] + h <= high[j] else -h
            m = model if j != 3 else Optics(z[3])
            columns.append(
                (
                    (means * m.render(physical(z)) - pred)
                    / (z[j] - x[j])
                    / np.sqrt(pred)
                ).ravel()
            )
        jac = np.column_stack(columns)
        norm = np.linalg.norm(jac, axis=0)
        if np.any(norm == 0):
            raise ValueError("Singular optical response")
        update = lsq_linear(
            jac / norm,
            ((obs - pred) / np.sqrt(pred)).ravel(),
            bounds=((low - x) * norm, (high - x) * norm),
            method="bvls",
        )
        if not update.success:
            raise RuntimeError(update.message)
        candidate = np.clip(x + update.x / norm, low, high)
        revised = Optics(candidate[3])
        trial = means * revised.render(physical(candidate))
        gain = deviance(pred) - deviance(trial)
        if gain <= 0:
            break
        model, x, pred = revised, candidate, trial
        if gain < 0.001:
            break
    return dict(
        values=[*physical(x), x[3]],
        gain=start - deviance(pred),
        pearson=np.mean((obs - pred) ** 2 / pred, axis=(1, 2)).tolist(),
        iterations=iteration + 1,
    )

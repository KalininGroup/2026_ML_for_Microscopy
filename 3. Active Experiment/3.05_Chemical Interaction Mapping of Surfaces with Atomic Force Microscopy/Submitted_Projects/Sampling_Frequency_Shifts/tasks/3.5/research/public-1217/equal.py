"""3.5 follow-up on the exposed CoPc grid. Preserve the selected two-component fit.
Use the remaining measurements to give 75% of sparse sites 20 heights instead of 19.
Compare with 31 uniform heights and a fixed power-law grid denser near the surface.
Primary comparison is full grid RMSE. Require improvement on jointly missing points
and on integrated contrast too. No inference about unobserved apex components.
"""

import json
import sys, hashlib
import h5py
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

with open(sys.argv[1], "rb") as raw:
    if (
        hashlib.file_digest(raw, "sha256").hexdigest()
        != "441277179fea0e882d7c50afa135e35f4babb768d755e1be87d7068359a32398"
    ):
        raise ValueError("Expected the verified CoPc HDF5 input")
with h5py.File(sys.argv[1], "r") as f:
    z = f["z"][::10]
    y = f["FrequencyShift"][:, :, ::10].astype(float).reshape(-1, len(z))
assert y.shape == (40000, 301) and np.all(np.diff(z) > 0)


def grid(n, power=1):
    ix = np.rint(np.linspace(0, 1, n) ** power * (len(z) - 1)).astype(int)
    assert len(set(ix)) == n
    return ix


def contrast(a):
    x = a - a.mean(0)
    for _ in range(2):
        x = cumulative_trapezoid(x[:, ::-1], z[::-1], axis=1, initial=0)[:, ::-1]
    return x


def errors(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


row, col = np.indices((200, 200)).reshape(2, -1)
dense = (row % 5 == 2) & (col % 5 == 2)
short = ~dense & ((row + col) % 4 == 0)
long = ~dense & ~short
y_dense = y[dense]
mu = y_dense.mean(0)
basis = np.linalg.svd(y_dense - mu, full_matrices=False)[2][:2].T
candidate = np.empty_like(y)
candidate[dense] = y_dense
observed = np.zeros_like(y, bool)
observed[dense] = True
for subset, levels in [(short, 19), (long, 20)]:
    idx = grid(levels)
    s = basis[idx]
    obs = np.ix_(subset, idx)
    fit = np.linalg.solve(s.T @ s + 0.001 * np.eye(2), s.T @ (y[obs] - mu[idx]).T)
    candidate[subset] = mu + fit.T @ basis.T
    candidate[obs] = y[obs]
    observed[obs] = True

assert observed.sum() == 40000 * 31
assert np.array_equal(candidate[observed], y[observed])
reference = contrast(y)
result = dict(
    measurements=int(observed.sum()),
    dense=int(dense.sum()),
    sparse19=int(short.sum()),
    sparse20=int(long.sum()),
)


def metrics(a, missed):
    return dict(
        rmse=errors(a, y),
        shared_missing_rmse=errors(a[missed], y[missed]),
        contrast=float(
            np.linalg.norm(contrast(a) - reference) / np.linalg.norm(reference)
        ),
    )


base = grid(31)
extra = grid(31, 1.5)
observed[:, base] = True
observed[:, extra] = True
missing = ~observed
result["common_points"] = int(missing.sum())
result["candidate"] = metrics(candidate, missing)
for key, idx in [("uniform", base), ("near_surface", extra)]:
    yhat = PchipInterpolator(z[idx], y[:, idx], axis=1)(z)
    assert np.allclose(yhat[:, idx], y[:, idx])
    result[key] = metrics(yhat, missing)
print(json.dumps(result, allow_nan=False))

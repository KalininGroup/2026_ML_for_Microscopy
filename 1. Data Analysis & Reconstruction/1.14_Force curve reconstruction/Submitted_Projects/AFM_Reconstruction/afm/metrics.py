"""Return one row per curve: RMS, largest miss, maximum and late minimum errors."""

import numpy as np

LIMITS = np.array([0.15, 0.50, 0.10, 0.10])


def errors(y, p):
    if y.shape != p.shape or y.ndim != 2:
        raise ValueError("Expected two matching matrices")
    y, p = y.astype(float), p.astype(float)
    n = y.shape[1]
    e = np.abs(y - p)
    return np.c_[
        np.sqrt((e**2).mean(1)),
        e.max(1),
        abs(y.max(1) - p.max(1)),
        abs(y[:, n // 2 :].min(1) - p[:, n // 2 :].min(1)),
    ]


def passed(e):
    return (e <= LIMITS).all(axis=1)

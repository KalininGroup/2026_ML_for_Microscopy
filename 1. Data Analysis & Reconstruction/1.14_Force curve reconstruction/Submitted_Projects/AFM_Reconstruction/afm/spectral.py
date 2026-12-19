"""Choose smooth and resonance kernels using source recordings only (kHz)."""

import itertools

import numpy as np


def power(n, h, f0, p):
    cutoff, exponent, bw, gain, floor = p
    f = np.arange(n // 2 + 1) * h / f0
    return (1 + gain / (1 + ((f - 1) / bw) ** 2)) / (
        1 + (f / cutoff) ** exponent
    ) + floor


def tune(train):
    # Exact expected squared error over the training examples for the two
    # alternating masks, pooling energy in each aliased pair of harmonics.
    params = list(
        itertools.product(
            [0.12, 0.25, 0.5],
            [4, 6, 8],
            [0.04, 0.10],
            [0, 10, 100, 1000],
            [1e-6, 1e-4, 0.001],
        )
    )
    loss = np.zeros(len(params))
    for x, h, f0 in train:
        s = np.asarray(x[::31], float)
        s = s[np.isfinite(s).all(1)]
        n = s.shape[1]
        k = n // 2
        e = (np.abs(np.fft.fft(s, axis=1) / n) ** 2).mean(0)
        for i, p in enumerate(params):
            a = power(n, h, f0, p)
            b = np.r_[a, a[-2:0:-1]]
            w = b[:k] / (b[:k] + b[k:])
            w[0] = 1
            loss[i] += 4 * np.sum(e[:k] * (1 - w) ** 2 + e[k:] * w**2) / len(train)
    return [
        min((loss[i], p) for i, p in enumerate(params) if bool(p[3]) == flag)[1]
        for flag in [False, True]
    ]

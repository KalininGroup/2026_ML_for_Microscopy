"""Material classes from element maps or a spectral cube, with the checks that make them believable.

Plain k-means on normalised maps and a small NMF for count spectra, both in NumPy so that every
step can be read. What matters more than the method: how much the class fractions move with the
seed, with the number of classes and with the half of the field the centres were fitted on.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def robust_scale(a: np.ndarray) -> np.ndarray:
    """Centre on the median and divide by the 5-95 percentile range (NaN kept)."""
    lo, mid, hi = np.nanpercentile(a, [5, 50, 95])
    return (a - mid) / max(hi - lo, 1e-30)


def kmeans(x: np.ndarray, k: int, seed: int = 0, n_iter: int = 100, n_starts: int = 5) -> tuple[np.ndarray, np.ndarray, float]:
    """k-means with k-means++ starts; the best of ``n_starts`` (a single start can stop in a poor optimum).

    ``x`` is [n, d]. Returns labels, centres (ordered by the first feature) and the explained variance.
    """
    rng = np.random.default_rng(seed)
    runs = [_kmeans_once(x, k, rng, n_iter) for _ in range(n_starts)]
    return max(runs, key=lambda r: r[2])


def _kmeans_once(x: np.ndarray, k: int, rng: np.random.Generator, n_iter: int) -> tuple[np.ndarray, np.ndarray, float]:
    centres = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d2 = np.min([((x - c) ** 2).sum(axis=1) for c in centres], axis=0)
        centres.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    centres = np.array(centres)
    labels = np.zeros(len(x), dtype=int)
    for i in range(n_iter):
        new = assign(x, centres)
        if i and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if np.any(labels == j):
                centres[j] = x[labels == j].mean(axis=0)
    order = np.argsort(centres[:, 0])  # a fixed order (by the first feature) makes runs comparable
    centres = centres[order]
    labels = assign(x, centres)
    inertia = ((x - centres[labels]) ** 2).sum()
    return labels, centres, float(1.0 - inertia / ((x - x.mean(axis=0)) ** 2).sum())


def assign(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    return np.argmin(((x[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2), axis=1)


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of samples with the same class after the best one-to-one matching of class names."""
    k = int(max(a.max(), b.max())) + 1
    table = np.zeros((k, k))
    np.add.at(table, (a, b), 1)
    rows, cols = linear_sum_assignment(-table)
    return float(table[rows, cols].sum() / len(a))


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa after the best matching of class names: 0 for chance agreement, 1 for identical maps.

    Plain agreement flatters when one class dominates: two unrelated maps that are each 90 %
    one class already agree on 82 % of the pixels.
    """
    k = int(max(a.max(), b.max())) + 1
    table = np.zeros((k, k))
    np.add.at(table, (a, b), 1)
    rows, cols = linear_sum_assignment(-table)
    table = table[:, cols[np.argsort(rows)]] / len(a)
    chance = float((table.sum(axis=0) * table.sum(axis=1)).sum())
    return float((np.trace(table) - chance) / max(1.0 - chance, 1e-12))


def fractions(labels: np.ndarray, k: int) -> list[float]:
    return [round(float(np.mean(labels == j)), 4) for j in range(k)]


def stability(x: np.ndarray, ks: tuple[int, ...] = (2, 3, 4, 5), seeds: tuple[int, ...] = tuple(range(10)),
              halves: np.ndarray | None = None) -> dict:
    """Class fractions for several numbers of classes and seeds, and how well runs agree.

    ``halves`` (bool per sample) splits the field in two: centres fitted on one half label the
    other, and those labels are compared with the ones from centres fitted on that half itself.
    """
    out: dict = {}
    for k in ks:
        runs = [kmeans(x, k, seed) for seed in seeds]
        frac = np.array([fractions(lab, k) for lab, _, _ in runs])
        pair = [agreement(runs[0][0], lab) for lab, _, _ in runs[1:]]
        row = {"fraction_mean": frac.mean(axis=0).round(4).tolist(), "fraction_min": frac.min(axis=0).tolist(),
               "fraction_max": frac.max(axis=0).tolist(), "lowest_agreement_with_seed_0": round(min(pair), 4) if pair else None,
               "explained_variance": round(float(np.mean([r[2] for r in runs])), 4)}
        if halves is not None:
            _, c_a, _ = kmeans(x[halves], k, seeds[0])
            _, c_b, _ = kmeans(x[~halves], k, seeds[0])
            row["agreement_across_halves"] = round(agreement(assign(x, c_a), assign(x, c_b)), 4)
        out[str(k)] = row
    return out


def nmf(v: np.ndarray, k: int, seed: int = 0, n_iter: int = 300) -> tuple[np.ndarray, np.ndarray, float]:
    """Non-negative factorisation v ~ w @ h by multiplicative updates (Frobenius norm).

    ``v`` is [n_pixels, n_channels] counts. Returns abundances w, spectra h (each normalised to
    sum 1, so w is in counts) and the relative residual.
    """
    rng = np.random.default_rng(seed)
    w = rng.random((v.shape[0], k)) + 0.1
    h = rng.random((k, v.shape[1])) + 0.1
    for _ in range(n_iter):
        h *= (w.T @ v) / (w.T @ w @ h + 1e-12)
        w *= (v @ h.T) / (w @ h @ h.T + 1e-12)
    norm = h.sum(axis=1, keepdims=True)
    h, w = h / norm, w * norm.T
    return w, h, float(np.linalg.norm(v - w @ h) / np.linalg.norm(v))

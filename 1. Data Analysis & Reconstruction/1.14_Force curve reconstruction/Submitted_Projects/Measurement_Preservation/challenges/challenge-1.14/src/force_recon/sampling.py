"""Retained-sample design: uniform grid versus training-derived D-optimal importance mask.

Importance mask protocol (no test-curve information is allowed):
1. Fit a rank-r PCA basis U (S x r) on TRAINING curves only.
2. Pivoted QR on U^T selects rows (sample indices) with maximum residual leverage.
3. Endpoints (first and last sample of the wave period) are always retained so no
   interpolation method has to extrapolate beyond observed support.
At test time the mask is a fixed function of (U, k) only; it never reads test values.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import qr


def retained_count(samples: int, fraction: float) -> int:
    k = int(round(samples * float(fraction)))
    return int(max(2, min(samples, k)))


def uniform_mask(samples: int, k: int) -> np.ndarray:
    if not 2 <= k <= samples:
        raise ValueError(f"k={k} outside [2, samples={samples}]")
    mask = np.unique(np.round(np.linspace(0, samples - 1, k)).astype(int))
    if len(mask) != k:
        # exact integer spacing fallback (only possible when k is very close to samples)
        mask = np.unique(np.linspace(0, samples - 1, k).round().astype(int))
        while len(mask) < k:
            for i in range(samples):
                if i not in set(mask.tolist()):
                    mask = np.sort(np.append(mask, i))
                    if len(mask) == k:
                        break
    return mask.astype(int)


def importance_mask(basis: np.ndarray, k: int) -> np.ndarray:
    """Training-derived D-optimal (max-volume) sample indices with anchored endpoints.

    basis: (S, r) PCA basis columns fitted ONLY on training curves.
    Returns sorted integer indices of length k.
    """
    basis = np.asarray(basis, dtype=np.float64)
    samples, r = basis.shape
    if not 2 <= k <= samples:
        raise ValueError(f"k={k} outside [2, samples={samples}]")
    if k == 2:
        return np.array([0, samples - 1], dtype=int)
    # qr on U^T (r x S) yields a full column pivoting vector of length S
    _, _, piv = qr(basis.T, pivoting=True, mode="economic")
    endpoints = {0, samples - 1}
    extra = [int(i) for i in piv if int(i) not in endpoints][: k - 2]
    mask = sorted(list(endpoints) + extra)
    if len(mask) != k:
        raise RuntimeError("importance mask construction failed")
    return np.asarray(mask, dtype=int)


def make_mask(samples: int, k: int, strategy: str, basis: np.ndarray | None = None) -> np.ndarray:
    if strategy == "uniform":
        return uniform_mask(samples, k)
    if strategy == "importance":
        if basis is None:
            raise ValueError("importance sampling requires a training PCA basis")
        return importance_mask(basis, k)
    raise ValueError(f"unknown sampling strategy {strategy!r}")


def mask_to_table(samples: int, k: int, strategy: str, mask: np.ndarray, phase: np.ndarray | None = None) -> list[dict]:
    rows = []
    for j, idx in enumerate(mask.tolist()):
        rows.append({"strategy": strategy, "k": k, "order": j, "sample_index": int(idx),
                     "phase_fraction": float(idx / (samples - 1)) if samples > 1 else 0.0})
    return rows

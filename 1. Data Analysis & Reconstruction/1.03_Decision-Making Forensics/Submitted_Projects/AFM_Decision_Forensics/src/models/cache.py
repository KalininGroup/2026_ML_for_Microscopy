"""Disk cache for expensive out-of-fold scores, keyed by method, trace and input fingerprint."""

import hashlib
from collections.abc import Callable

import numpy as np

from src.data.loading import RESULTS

CACHE_DIR = RESULTS / "cache"


def fingerprint(*parts: object) -> str:
    """Short stable hash of whatever determines the scores (feature list, seeds, model version)."""
    return hashlib.md5(repr(parts).encode()).hexdigest()[:8]


def cached_scores(method: str, trace: str, key: str, compute: Callable[[], np.ndarray]) -> np.ndarray:
    """Load the scores if this (method, trace, key) was computed before, else compute and save them."""
    path = CACHE_DIR / f"{method.replace(':', '').replace(' ', '_')}__{trace}__{key}.npy"
    if path.exists():
        return np.load(path)
    scores = compute()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, scores)
    return scores

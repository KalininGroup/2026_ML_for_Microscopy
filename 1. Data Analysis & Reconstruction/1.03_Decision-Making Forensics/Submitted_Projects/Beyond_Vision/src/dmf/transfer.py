"""Stored ("frozen") models: write them as plain numbers, apply them without refitting.

A stored model is a dict with the representation it expects, the standardiser fitted on
its training candidates, and one coefficient vector. Applying it involves no data from
the evaluation set other than the candidate features themselves.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from . import choice

REPRESENTATIONS = ("raw", "display", "both")


def stack_representations(raw: np.ndarray, display: np.ndarray) -> dict[str, np.ndarray]:
    """The three designs of decision D-026 from the raw and the per-patch rescaled features."""
    return {"raw": raw, "display": display, "both": np.concatenate([raw, display], -1)}


def columns(rep: str, names) -> list[str]:
    raw, disp = [f"raw:{n}" for n in names], [f"display:{n}" for n in names]
    return {"raw": raw, "display": disp, "both": raw + disp}[rep]


def record(coef: np.ndarray, scaler: choice.Standardiser, mode: str, rep: str, lam: float, names) -> dict:
    """One agent's fitted model as JSON-ready numbers."""
    coef = np.asarray(coef)
    assert coef.ndim == 1 and len(coef) == len(scaler.mean) == len(columns(rep, names))
    return {"mode": mode, "representation": rep, "lam": lam, "columns": columns(rep, names),
            "mean": scaler.mean.tolist(), "scale": scaler.scale.tolist(), "coef": coef.tolist()}


def resolve(models: dict, key: str) -> dict:
    """Follow a {"pointer": other_key} entry to the model it names."""
    m = models[key]
    return models[m["pointer"]] if "pointer" in m else m


def log_probs(models: dict, designs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Log choice probabilities (T, C) of every stored model on the given candidate sets."""
    out = {}
    for key in models:
        m = resolve(models, key)
        z = (designs[m["representation"]] - np.array(m["mean"])) / np.array(m["scale"])
        u = z @ np.array(m["coef"])
        out[key] = u - logsumexp(u, axis=-1, keepdims=True)
    return out

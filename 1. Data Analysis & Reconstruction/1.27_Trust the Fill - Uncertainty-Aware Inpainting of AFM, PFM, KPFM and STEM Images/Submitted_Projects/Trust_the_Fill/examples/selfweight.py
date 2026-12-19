"""One set of ensemble weights per image, fitted on visible measurements only."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from trustfill.adapters import checked_prediction
from trustfill.api import MASKS, Input, Prediction, Reconstructor
from trustfill.masks import proposals


def run_candidates(candidates, x):
    """Evaluate each classical reconstructor with only the current measured pixels."""
    mask = x.mask.copy()
    image = np.where(mask, np.nan, x.image)
    image.flags.writeable = mask.flags.writeable = False
    predictions = {}
    for name, (predict, params) in candidates.items():
        child = replace(x, image=image, mask=mask, config=deepcopy(params))
        predictions[name] = checked_prediction(child, predict(child))
    return predictions


def inner_masks(x, checks):
    """Independently mask the original visible context. Never accumulate holes."""
    if x.mask_kind not in MASKS:
        raise ValueError(f"unknown geometry {x.mask_kind}")
    visible = ~x.mask
    size = int(visible.sum())
    if not size:
        raise ValueError("selfweight requires visible measurements")
    if size < 2:
        return
    rng = np.random.default_rng([34, x.seed])
    seen = set()
    for index in range(checks):
        best, fraction = None, 0
        for shape, _ in proposals(x.mask_kind, visible, rng, index):
            inner = shape & visible
            count = int(inner.sum())
            if not 0 < count < size or inner.tobytes() in seen:
                continue
            # Keep the requested scan horizon. For spatial holes prefer intact shapes.
            if x.mask_kind in ("cutoff", "scan_lines", "dropped_pixels"):
                best = inner
                break
            support = count / int(shape.sum())
            if support > fraction:
                best, fraction = inner, support
        if best is not None:
            seen.add(best.tobytes())
            yield best


def probe(members, x, checks):
    """A small residual Gram matrix per mask suffices for all simplex weights."""
    matrices, diagnostics = [], []
    for inner in inner_masks(x, checks):
        missing = x.mask | inner
        child = replace(x, image=np.where(missing, np.nan, x.image), mask=missing)
        predictions = run_candidates(members, child)
        # Recompute the loss scale without I. Only this scoring step sees its labels.
        scale = np.ptp(child.image[~missing].astype(float)) or 1.0
        target = x.image[inner].astype(float)
        errors = np.stack(
            [(p.mean[inner] - target) / scale for p in predictions.values()]
        )
        matrices.append(errors @ errors.T / target.size)
        info = {"pixels": int(target.size)}
        if "fourier" in predictions:
            info["fourier_fallback"] = predictions["fourier"].metadata["fallback"]
        diagnostics.append(info)
    return matrices, diagnostics


def weights(gram, ridge):
    """Minimize relative squared error plus a penalty toward equal weights."""
    k = len(gram)
    uniform = np.full(k, 1 / k)
    scale = gram.diagonal().mean()
    if scale == 0:
        return uniform
    # On the simplex ||w - uniform||² = ||w||² - 1/k.
    q = gram / scale + ridge * np.eye(k)
    result = minimize(
        lambda w: w @ q @ w,
        uniform,
        jac=lambda w: 2 * (q @ w),
        method="SLSQP",
        bounds=[(0, 1)] * k,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1,
            "jac": lambda w: np.ones(k),
        },
        options={"ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"selfweight optimization failed: {result.message}")
    w = np.where(result.x < 1e-12, 0, result.x)
    return w / w.sum()


def build(members, checks, ridge) -> Reconstructor:
    """Fit one set of nonnegative weights per image from two visible-only probes."""

    def predict(x: Input) -> Prediction:
        matrices, diagnostics = probe(members, x, checks)
        k = len(members)
        gram = np.mean(matrices, axis=0) if matrices else np.zeros((k, k))
        w = dict(zip(members, weights(gram, ridge).tolist(), strict=True))
        # Restore I and re-estimate every contributing model on the actual input.
        active = {n: m for n, m in members.items() if w[n] > 0}
        predictions = run_candidates(active, x)
        mean = sum(w[n] * p.mean.astype(float) for n, p in predictions.items())
        mean[~x.mask] = x.image[~x.mask]
        return Prediction(
            mean,
            metadata={
                "weights": w,
                "gram": gram.tolist(),
                "checks": diagnostics,
                "candidates": {n: p.metadata for n, p in predictions.items()},
            },
        )

    return predict

"""Convert patch-level scores into comparable area fractions and disagreement scores."""

import math

import numpy as np
from scipy.special import expit

from .files import check
from .pixels import interpolate
from .starter import otsu

TOL = 5.0  # percentage points
EPS = 1e-10


def threshold(values):
    """Exact Otsu split on real-valued patch scores. Ties use the first split."""
    ordered = np.sort(np.asarray(values, dtype=float).ravel())
    if len(ordered) < 2 or not np.isfinite(ordered).all():
        raise ValueError("Need at least two finite logits")
    if ordered[0] == ordered[-1]:
        return None
    n = len(ordered)
    k = np.arange(1, n)
    # The between-group variance is k(n-k)/n² times the squared
    # difference of group means. Centering cancels n² exactly.
    c = np.cumsum(ordered - ordered.mean())[:-1]
    between = c * c / (k * (n - k))
    between[ordered[1:] == ordered[:-1]] = -1.0
    i = int(np.argmax(between))
    return float((ordered[i] + ordered[i + 1]) / 2)


def local_readout(logits, dense):
    """Split the learned scores. Re-estimate four cuts without a quadrant as a stress check."""
    x = np.asarray(logits)
    if x.shape != (64, 64):
        raise ValueError("Expected a 64 by 64 logit grid")
    z = dense
    cut = threshold(x)
    if cut is None:
        return {
            "local": float(expit(z).mean(dtype=float)),
            "cut": None,
            "span_pp": None,
            "degenerate": True,
        }
    fractions = [float((z >= cut).mean())]
    blocks = x.reshape(2, 32, 2, 32).transpose(0, 2, 1, 3).reshape(4, -1)
    for skip in range(4):
        alt = threshold(blocks[np.arange(4) != skip])
        if alt is None:
            return {
                "local": fractions[0],
                "cut": cut,
                "span_pp": None,
                "degenerate": True,
            }
        fractions.append(float((z >= alt).mean()))
    return {
        "local": fractions[0],
        "cut": cut,
        "span_pp": 100 * float(np.ptp(fractions)),
        "degenerate": False,
    }


def metrics(logits):
    """The soft mean, hard count and local split share the same interpolated scores."""
    dense = interpolate(logits)
    probability = expit(dense)
    return dict(
        soft=float(probability.mean(dtype=float)),
        hard=float((probability >= 0.5).mean()),
        **local_readout(logits, dense),
    )


def envelope(stats, *, include_hard=True):
    """The radius measures internal disagreement in pp, not a confidence interval."""
    values = [stats["soft"], stats["local"]]
    if include_hard:
        values.append(stats["hard"])
    check(all(math.isfinite(x) and 0 <= x <= 1 for x in values), "Invalid area")
    low, high = min(values), max(values)
    return {
        "lo": low,
        "hi": high,
        "mid": (low + high) / 2,
        "radius_pp": 50 * (high - low),
        "unresolved": bool(stats["degenerate"]),
    }


def occupancy(prob, neighbors):
    """Three summaries of the same pixels. A fourth, adaptive split is used on conflict."""
    for x in (prob, neighbors):
        check(
            x.shape == (64, 64)
            and np.isfinite(x).all()
            and x.min() >= 0
            and x.max() <= 1,
            "Invalid probability grid",
        )
    vals = {
        "probability": float(prob.mean()),
        "threshold": float(np.mean(prob >= 0.5)),
        "neighbors": float(neighbors.mean()),
    }
    p = vals["probability"]
    disagreement = 100 * max(abs(p - x) for x in vals.values())
    constant = np.ptp(prob) <= 1e-10
    cut = otsu(prob)
    if constant:
        choice = "probability"
    elif disagreement <= TOL:
        middle = sorted(vals.values())[1]
        choice = next(k for k in vals if vals[k] == middle)
    else:
        choice = "adaptive"
    revised = float(np.mean(prob >= cut)) if choice == "adaptive" else vals[choice]
    return dict(
        **vals,
        estimate=revised,
        revision=100 * abs(revised - p),
        uniform=bool(constant),
        mask="small_" + choice,
        adaptive_cut=cut,
        sensitivity=disagreement,
    )


def guarded_long(stats):
    """Half the larger of quadrant spread and hard-versus-local difference, in pp."""
    if stats["degenerate"]:
        return None
    return max(stats["span_pp"] / 2, 50 * abs(stats["local"] - stats["hard"]))

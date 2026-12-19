"""Disjoint training and scoring for within-scan comparisons."""

import numpy as np
from scipy.signal import resample

from .metrics import LIMITS, errors, passed
from .sampling import reconstruct


def compare(pilots, test, k):
    for adaptive in (False, True):
        cols, p = reconstruct(pilots, test, k, adaptive)
        e = errors(test, p)
        yield ("adaptive" if adaptive else "uniform"), cols, p, e


def map_predictions(x, side, k, adaptive, offset=0, *, with_hidden=False):
    """Return the forward map predictions. Input rows are forward then reverse."""
    if x.shape[0] != 2 * side**2:
        raise ValueError("Expected both raster directions")
    ids = np.arange(2 * side) * side + np.random.default_rng(114).integers(
        0, side, 2 * side
    )
    alt = ids // side * side + (ids + 1) % side
    y = np.empty_like(x[: side**2])
    hidden = []
    for a, b in [(ids, np.setdiff1d(np.arange(side**2), ids)), (alt, ids[:side])]:
        cols, y[b] = reconstruct(x[a], x[b], k, adaptive, offset)
        if with_hidden:
            missing = np.setdiff1d(np.arange(x.shape[1]), cols)
            hidden.append(
                np.abs(x[np.ix_(b, missing)].astype(float) - y[np.ix_(b, missing)])
            )
    if with_hidden:
        return y, np.concatenate(hidden).ravel()
    return y


def fourier(test, offset):
    obs = test[:, offset::2]
    pred = np.roll(resample(obs, test.shape[1], axis=1), offset, axis=1)
    pred[:, offset::2] = obs
    return passed(errors(test, pred)).mean()


def paired_counts(x, side, k):
    """Tally paired decisions without returning curves, errors or pixel locations."""
    counts = []
    for use_anchors in [False, True]:
        p = map_predictions(x, side, k, use_anchors)
        e = errors(x[: len(p)], p)
        counts.append(
            np.stack(
                [
                    passed(e),
                    *(
                        e[:, 3] <= t
                        for t in [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.2, 0.25, 0.5]
                    ),
                ]
            )
        )
    for label, u, a in zip(
        [
            "all",
            "0.025",
            "0.05",
            "0.075",
            "0.10",
            "0.125",
            "0.15",
            "0.20",
            "0.25",
            "0.50",
        ],
        *counts,
    ):
        yield [
            k,
            label,
            int((u & a).sum()),
            int((u & ~a).sum()),
            int((~u & a).sum()),
            int((~u & ~a).sum()),
        ]


def map_statistics(x, side, budgets=(30, 50, 75)):
    """One row per sampling pattern. Hidden errors exclude copied points."""
    for k in budgets:
        stride, rem = divmod(x.shape[1], k)
        if rem:
            raise ValueError("Equal stride requires a budget that divides the cycle")
        for offset in range(-1, stride):
            adaptive = offset == -1
            pred, hidden = map_predictions(
                x, side, k, adaptive, max(0, offset), with_hidden=True
            )
            e = errors(x[: len(pred)], pred)
            record = {
                "k": k,
                "method": "adaptive" if adaptive else "uniform",
                "start": "selected" if adaptive else offset,
                "n": len(pred),
                "passed": int(passed(e).sum()),
                "hidden": len(hidden),
            }
            for label, v in zip(
                ["hidden", "maximum", "dip"], [hidden, e[:, 2], e[:, 3]]
            ):
                for stat, value in zip(
                    ["mean", "p50", "p90", "p95"],
                    [v.mean(), *np.percentile(v, [50, 90, 95])],
                ):
                    record[f"{label}_{stat}_nN"] = float(value)
            yield record


def threshold_sweep(x, side, k=50):
    """Fit each pattern once, then change only the four scoring thresholds."""
    stride, remainder = divmod(x.shape[1], k)
    if remainder:
        raise ValueError("The reading budget must divide the cycle length")
    for start in range(-1, stride):
        adaptive = start == -1
        pred = map_predictions(x, side, k, adaptive, max(start, 0))
        e = errors(x[: len(pred)], pred)
        for scale in (1.0, 0.75, 0.5):
            yield {
                "k": k,
                "method": "adaptive" if adaptive else "uniform",
                "start": "selected" if adaptive else start,
                "limit_scale": scale,
                "n": len(e),
                "passed": int((e <= scale * LIMITS).all(axis=1).sum()),
            }

# Author: William W. Hyatt II

"""Compare the contact points picked by XGBoost, the CNN and the U-Nets."""

import numpy as np
from .contact_model import N_POINTS, decode


def _window_mass(cdf, center):
    """Calculate the probability of contact within five samples of the proposed point."""
    padded = np.pad(cdf, ((0, 0), (1, 0)))
    rows = np.arange(len(center))
    return (padded[rows, np.minimum(center+6, N_POINTS)]
            - padded[rows, np.maximum(center-5, 0)])


def decide(force, xgb_cdf, cnn_cdf, pretrained_cdfs):
    """Use the neural network predictions when they agree and the XGBoost range is wide."""
    signal, scores, compact, seeds = map(np.asarray, (force, xgb_cdf, cnn_cdf, pretrained_cdfs))
    if (signal.ndim != 2 or signal.shape[1] != N_POINTS or len(signal) == 0
            or scores.shape != signal.shape or compact.shape != signal.shape
            or seeds.shape != (3, *signal.shape)
            or not all(np.isfinite(a).all() for a in (signal, scores, compact, seeds))):
        raise ValueError("Expected N by 306 traces and scores, plus three aligned U-Net CDFs.")
    for cdf in (compact, seeds):
        if (np.any(cdf[..., 0] < -1e-5) or np.any(np.diff(cdf, axis=-1) < -1e-5)
                or not np.allclose(cdf[..., -1], 1, rtol=0, atol=1e-5)):
            raise ValueError("Each neural CDF must be nondecreasing and end at 1.")
    x = decode(scores)
    width = decode(scores, .9) - decode(scores, .1)
    c = decode(compact)
    mean = seeds.mean(axis=0)
    p = decode(mean)
    votes = np.vstack([c, *(decode(seed) for seed in seeds)])
    span = np.ptp(votes, axis=0)
    alt = (c+p+1)//2
    consensus = (span <= 5) & (p >= votes.min(axis=0)) & (p <= votes.max(axis=0))
    switch = (width > 10) & consensus
    adaptive = np.where(switch, alt, x)
    support = np.minimum(_window_mass(mean, alt), _window_mass(compact, alt))
    distinct = np.abs(x-alt) > 10
    strong = switch & distinct & (support >= .5)
    rows = np.arange(len(signal))[:, None]
    level = np.median(signal[rows, np.clip(alt[:, None]+np.arange(-1, 2), 0, N_POINTS-1)], 1)
    rising = alt + 11 < N_POINTS
    for w in (5, 11):
        after = signal[rows, np.minimum(alt[:, None]+np.arange(2, w+1), N_POINTS-1)]
        rising &= np.median(after, axis=1) > level
    spread = np.ptp(np.vstack([x,c,p]), axis=0)
    return dict(point=adaptive+1, review=(spread > 10) | (span > 10),
                xgb=x+1, cnn=c+1, pretrained=p+1, xgb_width=width,
                neural_span=span, spread=spread, neural_support=support,
                proposed=alt+1, switch=(adaptive != x),
                selective=np.where(strong & rising, alt, x)+1)

"""Estimator v2: the reactor log fixes what it knows (main median = 0.85 x catalyst); measurements set only what it
cannot (shared width sigma, extra kinds). Thin samples (catalyst < 2.2 nm) return the prior: our measurements of
SWCNT bundles are biased and these samples carry little weight in W1 (nm).

All in log-diameter. Image-free; no truth.
"""
import numpy as np
from estimate import mixture_quantiles

DEFAULTS = dict(
    noise=0.18,       # per-measurement log-noise inside the agent incl. outliers (tuned on train S1..S22)
    k_sigma=10.0,     # pseudo-count pulling sigma toward the prior sigma
    shift_min_n=15,   # main median may move only with at least this many main-mode measurements ...
    shift_thr=0.06,   # ... and only if |measured mode - prior| exceeds this (log units), and only by the excess
    win=2.5,          # main-mode window in units of the total width
    extra_min=3,      # an extra kind needs at least this many measurements ...
    extra_frac=0.15,  # ... and this fraction of all measurements
    k_extra=5.0,      # pseudo-count shrinking an extra kind's weight toward 0
    sig_lo=0.07, sig_hi=0.40,
)


def _main_mode(y, c0, s_tot, win, iters=5):
    c = c0
    for _ in range(iters):
        m = np.abs(y - c) < win * s_tot
        if m.sum() < 3:
            return c0, m
        c = float(np.median(y[m]))
    return c, np.abs(y - c) < win * s_tot


def fit2(diams_nm, prior_kinds, catalyst_nm, **kw):
    p = {**DEFAULTS, **kw}
    kinds = [dict(k) for k in prior_kinds]
    d = np.asarray(diams_nm, float)
    if catalyst_nm < 2.2 or d.size < 3:
        return kinds
    main = max(range(len(kinds)), key=lambda i: kinds[i]["weight"])
    m0 = np.log(kinds[main]["median_nm"]); s0 = float(kinds[main]["sigma"])
    y = np.log(np.maximum(d, 0.3))
    s_tot0 = np.sqrt(s0 ** 2 + p["noise"] ** 2)
    c, inm = _main_mode(y, m0, s_tot0, p["win"])
    n_main = int(inm.sum())
    # sigma from the main mode: robust spread, minus measurement noise, shrunk toward the prior
    if n_main >= 3:
        mad = 1.4826 * np.median(np.abs(y[inm] - c))
        # the window truncates the tails: correct MAD for a +-win*s truncation (approx. 1 for win >= 2.5)
        s2 = max(mad ** 2 - p["noise"] ** 2, p["sig_lo"] ** 2)
        s2 = (p["k_sigma"] * s0 ** 2 + n_main * s2) / (p["k_sigma"] + n_main)
        sig = float(np.clip(np.sqrt(s2), p["sig_lo"], p["sig_hi"]))
    else:
        sig = s0
    # main median: anchored; moves only by the part of the disagreement beyond the threshold
    shift = 0.0
    if n_main >= p["shift_min_n"] and abs(c - m0) > p["shift_thr"]:
        shift = np.sign(c - m0) * (abs(c - m0) - p["shift_thr"])
    for k in kinds:
        k["sigma"] = sig
    kinds[main]["median_nm"] = float(np.exp(m0 + shift))
    # extra kind: measurements far outside the main mode, placed as a RATIO to the measured mode
    out = ~(np.abs(y - c) < max(3.0, p["win"]) * np.sqrt(sig ** 2 + p["noise"] ** 2))
    n_out = int(out.sum())
    if n_out >= max(p["extra_min"], p["extra_frac"] * d.size):
        yo = y[out]
        hi = yo[yo > c]; lo = yo[yo < c]
        grp = hi if hi.size >= lo.size else lo
        if grp.size >= p["extra_min"]:
            ratio = float(np.exp(np.median(grp) - c))
            w_e = grp.size / (d.size + p["k_extra"])
            for k in kinds:
                k["weight"] *= (1 - w_e)
            kinds.append(dict(weight=w_e, median_nm=float(np.exp(m0 + shift) * ratio), sigma=sig))
    return kinds


def estimate2_quantiles(diams_nm, prior_kinds, catalyst_nm, n=2000, **kw):
    return mixture_quantiles(fit2(diams_nm, prior_kinds, catalyst_nm, **kw), n=n)

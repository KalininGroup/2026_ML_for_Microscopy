"""A's submission path (module A's axis fit -> template match -> D-018 tolerance-box argmax). OWNER: A.

Moved here unchanged from `ch_team/inference.py` (lab log entry 35). That file is C's (its header
says "Nobody else edits this file"); A had filled it under D-030 while C's role was believed
unassigned. C's own pipeline lives there on c/inference and is the team's submission path; this
module keeps A's pipeline reproducible (it produced submissions/archive/a_test_v1_margin.csv, formerly submissions/test_v1_margin.csv) without touching
C's file, so a/axis-fit merges after c/inference with no conflict.

Pipeline: `cache.fit_cached` (module A's axis fit) -> `nuisance.match_best` (template scores under
the chosen axes) -> `posterior` (softmax of scores at temperature T) -> `box_argmax` over the full
126-cell lattice, including cells with no computed cascade.

Do-no-harm default (D-030): `temperature=0` puts all mass on the best-scoring cascade, and the
tie-break then returns that cascade's own cell - so the default is exactly the matcher's argmax.
A non-zero T ships only after it is calibrated on self-minted items and passes the paired screen.
"""
from functools import lru_cache
import numpy as np
import cascade_hunters as ch
from .interfaces import Prediction

TOL_THETA, TOL_EPS = 0.021, 1.0001          # the organisers' padded tolerances
TEMPERATURE = 0.0                           # D-018 rule is identity until T is calibrated


@lru_cache(maxsize=1)
def lattice():
    """(theory index rows, 126 candidate cells as (theta, eps, w0w1)), from the theory index."""
    idx = ch.theory_index()
    th = sorted({r["theta"] for r in idx})
    ep = sorted({r["eps"] for r in idx})
    ww = sorted({r["w0w1"] for r in idx})
    cells = [(t, e, w) for t in th for e in ep for w in ww]
    return {r["name"]: r for r in idx}, cells


def posterior(scores, temperature=TEMPERATURE):
    """Template correlations -> weights over cascades. T=0 is a point mass on the argmax."""
    names = list(scores)
    s = np.array([scores[n] for n in names], float)
    if temperature <= 0:
        w = (s == s.max()).astype(float)
    else:
        w = np.exp((s - s.max()) / temperature)
    w /= w.sum()
    return dict(zip(names, w))


def box_argmax(post):
    """D-018: the lattice cell whose tolerance box holds the most posterior mass.

    Ties go to the cell of the highest-weight cascade, then to the first cell in lattice order, so a
    point-mass posterior returns its own cascade's cell exactly.
    """
    idx, cells = lattice()
    rows = [(idx[n]["theta"], idx[n]["eps"], idx[n]["w0w1"], p) for n, p in post.items() if p > 0]
    th, ep, ww, p = (np.array(c, float) for c in zip(*rows))
    mode = rows[int(np.argmax(p))][:3]
    best, best_cell = -1.0, None
    for c in cells:
        m = p[(np.abs(th - c[0]) <= TOL_THETA) & (np.abs(ep - c[1]) <= TOL_EPS)
              & (np.abs(ww - c[2]) < 1e-6)].sum()
        if m > best + 1e-12 or (abs(m - best) <= 1e-12 and c == mode):
            best, best_cell = m, c
    return best_cell, float(best)


def predict(pe, matcher=None, temperature=TEMPERATURE) -> Prediction:
    """Axes -> template scores under the selected axes -> tolerance-box point estimate."""
    from . import cache
    from .nuisance import match_best
    if matcher is None:
        matcher = _default_matcher()
    axes = cache.fit_cached(pe, matcher=matcher)
    name, scores, used = match_best(pe, axes, matcher=matcher)
    post = posterior(scores, temperature)
    (theta, eps, w0w1), _ = box_argmax(post)
    return Prediction(theta=float(theta), eps=float(eps), w0w1=float(w0w1),
                      posterior=post if temperature > 0 else None, cascade=name)


@lru_cache(maxsize=1)
def _default_matcher():
    from cascade_hunters.baseline import Baseline
    return Baseline()

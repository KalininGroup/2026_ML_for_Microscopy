"""Decision layer: answers that minimise the expected score loss of score.py (07 § 9; WP7).

The scorer's loss for one parameter is |log10((max(p, 0) + ε)/(t + ε))| with ε = 1e-4 for rates
(1/s) and 1e-3 for D_anchor (µm²/s). Under a posterior for t:

- **single parameter**: the minimiser is the posterior median of log10(t + ε), mapped back
  (``median_answer``);
- **koff and kdig together**: both are fixed by kloss and f = kdig/kloss, so the answer pair is
  (1 − f*)·kloss, f*·kloss with f* minimising the posterior expectation of the summed loss
  (``decide_pair``). An exact kdig = 0 (f* = 0) comes out only when the posterior mass near
  f = 0 pays for the risk: answering 0 when kdig = 0.01 1/s costs 2.0, answering 1e-4 when the
  truth is 0 costs 0.30 (cost table of docs/06-submission.md).

Everything here is pure NumPy on posterior grids or weighted samples; no I/O.
"""

from __future__ import annotations

import numpy as np

EPS_RATE = 1e-4   # score.py floor for kon, koff, kdig (1/s)
EPS_D = 1e-3      # score.py floor for D_anchor (µm²/s)


def log_err(pred, true, eps: float = EPS_RATE):
    """The scorer's per-movie error |log10((max(pred, 0) + ε)/(true + ε))|."""
    pred = np.maximum(np.asarray(pred, float), 0.0)
    return np.abs(np.log10((pred + eps) / (np.asarray(true, float) + eps)))


def weighted_quantile(values, weights, q):
    """Quantile(s) q of a discrete distribution (values, weights), by the step CDF."""
    v = np.asarray(values, float).ravel()
    w = np.asarray(weights, float).ravel()
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w)
    c /= c[-1]
    idx = np.searchsorted(c, np.atleast_1d(q), side="left")
    out = v[np.minimum(idx, v.size - 1)]
    return out if np.ndim(q) else float(out[0])


def median_answer(values, weights, eps: float = EPS_RATE) -> float:
    """Answer minimising E|log10((p + ε)/(t + ε))| under (values, weights): the weighted median
    of log10(t + ε), mapped back to t (never below 0)."""
    z = np.log10(np.maximum(np.asarray(values, float), 0.0) + eps)
    return float(max(10 ** weighted_quantile(z, weights, 0.5) - eps, 0.0))


def pair_loss(f_star, f_grid, kloss: float, eps: float = EPS_RATE) -> np.ndarray:
    """Loss matrix [i, j]: summed koff and kdig error when answering f_star[i] and the truth is
    f_grid[j] (kloss fixed, 1/s)."""
    fs = np.asarray(f_star, float)[:, None]
    ft = np.asarray(f_grid, float)[None, :]
    return (np.abs(np.log10((fs * kloss + eps) / (ft * kloss + eps)))
            + np.abs(np.log10(((1 - fs) * kloss + eps) / ((1 - ft) * kloss + eps))))


def decide_pair(post_f, f_grid, kloss: float, eps: float = EPS_RATE,
                candidates=None) -> tuple[float, float]:
    """f* minimising the expected summed (koff, kdig) loss under the posterior ``post_f`` on
    ``f_grid`` (candidates default to the grid itself). Returns (f*, its expected loss)."""
    p = np.asarray(post_f, float)
    p = p / p.sum()
    cand = np.asarray(f_grid if candidates is None else candidates, float)
    el = pair_loss(cand, f_grid, kloss, eps) @ p
    j = int(np.argmin(el))
    return float(cand[j]), float(el[j])


def interval(values, weights, level: float = 0.90) -> tuple[float, float]:
    """Central ``level`` interval of a discrete distribution (values, weights)."""
    a = (1.0 - level) / 2.0
    lo, hi = weighted_quantile(values, weights, [a, 1.0 - a])
    return float(lo), float(hi)

"""Conditional logit for 1-of-C choices, for one agent or several agents on shared sets.

Utility of candidate c at step t for agent a:  U[a, t, c] = X[t, c, :] . B[a, :]
Choice probability:                            P = softmax over c.

Four ways to tie the agents' coefficient vectors B[a] together:

independent : B[a] free                         penalty lam/2 * sum ||B[a]||^2
shared      : B[a] = w                          penalty lam/2 * ||w||^2
scaled      : B[a] = exp(theta[a]) * w,         theta[0] = 0  (same preference direction,
                                                agent-specific positive sharpness)
partial     : B[a] = c + D[a]                   penalty lam/2 * ||c||^2 + lam_dev/2 * sum ||D[a]||^2

X must already be standardised with statistics from the training steps only.

The independent, shared and partial objectives are convex. The scaled objective is not
(a product of parameters), is anchored on the first agent, and can be sensitive to the
starting point; it is a comparator, and ``scripts/run_optimizer_checks.py`` examines it.
Every fit records the optimiser's status in a module-level tally (``fit_report``); a fit
that ends with non-finite values raises, and one the optimiser does not call converged
is counted and warned about, never silently accepted as converged.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

MODES = ("shared", "scaled", "partial", "independent")
_THETA_RIDGE = 1e-2
_TALLY: dict[str, dict] = {}


class ConvergenceWarning(UserWarning):
    """The optimiser stopped without reporting convergence."""


def _record(mode: str, result) -> None:
    row = _TALLY.setdefault(mode, {"fits": 0, "not_converged": 0, "max_abs_gradient": 0.0,
                                   "max_iterations": 0, "messages": {}})
    message = result.message if isinstance(result.message, str) else result.message.decode()
    row["fits"] += 1
    row["not_converged"] += int(not result.success)
    row["max_abs_gradient"] = max(row["max_abs_gradient"], float(np.abs(result.jac).max()))
    row["max_iterations"] = max(row["max_iterations"], int(result.nit))
    row["messages"][message] = row["messages"].get(message, 0) + 1
    if not result.success:
        warnings.warn(f"choice.fit(mode={mode!r}) did not converge: {message}", ConvergenceWarning, stacklevel=3)


def fit_report(reset: bool = False) -> dict:
    """Optimiser status of every fit since the last reset, per mode. The gradient is that of
    the penalised objective at the returned point, per parameter (largest absolute entry)."""
    out = {mode: {**row, "messages": dict(row["messages"])} for mode, row in _TALLY.items()}
    if reset:
        _TALLY.clear()
    return out


@dataclass(frozen=True)
class Standardiser:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardiser":
        flat = x.reshape(-1, x.shape[-1])
        scale = flat.std(0)
        return cls(flat.mean(0), np.where(scale > 1e-12, scale, 1.0))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.scale


def log_probs(x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Log choice probabilities, shape (A, T, C), for coefficients of shape (A, F)."""
    u = np.einsum("tcf,af->atc", x, np.atleast_2d(coef))
    return u - logsumexp(u, axis=2, keepdims=True)


def _nll_and_grad(coef: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Negative log-likelihood summed over agents and steps, and d/d coef (A, F)."""
    logp = log_probs(x, coef)
    a_idx, t_idx = np.indices(y.shape)
    nll = -logp[a_idx, t_idx, y].sum()
    expected = np.einsum("atc,tcf->af", np.exp(logp), x)
    observed = x[t_idx, y].sum(1)
    return nll, expected - observed


def fit(
    x: np.ndarray,
    y: np.ndarray,
    mode: str = "independent",
    lam: float = 1.0,
    lam_dev: float = 1.0,
    start: np.ndarray | None = None,
    options: dict | None = None,
) -> np.ndarray:
    """Fit and return the (A, F) coefficient matrix.

    x : (T, C, F) standardised features.   y : (A, T) or (T,) chosen indices.
    start : optional starting point in the mode's own parameterisation (for multi-start
            checks of the non-convex scaled mode); the default start is deterministic.
    options : optional L-BFGS-B options (tolerance checks only; results use the defaults).
    """
    y = np.atleast_2d(np.asarray(y))
    n_agents, n_feat = y.shape[0], x.shape[-1]

    if mode == "independent":
        def unpack(v):
            return v.reshape(n_agents, n_feat)

        def objective(v):
            coef = unpack(v)
            nll, g = _nll_and_grad(coef, x, y)
            return nll + 0.5 * lam * (coef ** 2).sum(), (g + lam * coef).ravel()

        n_par = n_agents * n_feat

    elif mode == "shared":
        def unpack(v):
            return np.tile(v, (n_agents, 1))

        def objective(v):
            nll, g = _nll_and_grad(unpack(v), x, y)
            return nll + 0.5 * lam * (v ** 2).sum(), g.sum(0) + lam * v

        n_par = n_feat

    elif mode == "scaled":
        def unpack(v):
            scale = np.exp(np.concatenate([[0.0], v[n_feat:]]))
            return scale[:, None] * v[None, :n_feat]

        def objective(v):
            w, theta = v[:n_feat], v[n_feat:]
            scale = np.exp(np.concatenate([[0.0], theta]))
            nll, g = _nll_and_grad(scale[:, None] * w[None], x, y)
            g_w = (scale[:, None] * g).sum(0) + lam * w
            g_theta = (scale * (g @ w))[1:] + _THETA_RIDGE * theta
            value = nll + 0.5 * lam * (w ** 2).sum() + 0.5 * _THETA_RIDGE * (theta ** 2).sum()
            return value, np.concatenate([g_w, g_theta])

        n_par = n_feat + n_agents - 1

    elif mode == "partial":
        def unpack(v):
            return v[None, :n_feat] + v[n_feat:].reshape(n_agents, n_feat)

        def objective(v):
            common, dev = v[:n_feat], v[n_feat:].reshape(n_agents, n_feat)
            nll, g = _nll_and_grad(common[None] + dev, x, y)
            value = nll + 0.5 * lam * (common ** 2).sum() + 0.5 * lam_dev * (dev ** 2).sum()
            return value, np.concatenate([g.sum(0) + lam * common, (g + lam_dev * dev).ravel()])

        n_par = n_feat * (n_agents + 1)

    else:
        raise ValueError(f"unknown mode {mode!r}")

    if start is None:
        start = np.zeros(n_par)
        if mode == "scaled":
            start[:n_feat] = 1e-3  # the gradient w.r.t. theta vanishes at w = 0
    elif np.shape(start) != (n_par,):
        raise ValueError(f"start must have shape ({n_par},) for mode {mode!r}")
    result = minimize(objective, np.asarray(start, dtype=float), jac=True, method="L-BFGS-B",
                      options=options)
    coef = unpack(result.x)
    if not (np.isfinite(result.fun) and np.isfinite(coef).all()):
        raise FloatingPointError(f"choice.fit(mode={mode!r}) ended with non-finite values: {result.message}")
    _record(mode, result)
    return coef

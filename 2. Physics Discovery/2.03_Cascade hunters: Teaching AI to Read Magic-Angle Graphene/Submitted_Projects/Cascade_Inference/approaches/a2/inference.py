"""Core multi-template probabilistic inference and decision rules for A2.

Holds the official Cascade Hunters Baseline.scores(didv, gate) matcher fixed and
maps its 86 Pearson correlation scores to parameter estimates and optional
action-centered RMS uncertainties.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq, minimize_scalar

PROFILE_EPS = 1e-12
TIE_TOL = 1e-12
THETA_NEAR = 0.02
EPS_NEAR = 1.0
BETA_BOUNDS = (0.0, 5000.0)


@dataclass(frozen=True)
class GridSpec:
    names: tuple[str, ...]
    thetas: np.ndarray
    epss: np.ndarray
    w0w1s: np.ndarray
    H_grid: np.ndarray  # shape (N, N), float64 of 0.0 / 1.0

    @classmethod
    def from_index(cls, index):
        names = tuple(str(r["name"]) for r in index)
        thetas = np.array([float(r["theta"]) for r in index], dtype=np.float64)
        epss = np.array([float(r["eps"]) for r in index], dtype=np.float64)
        w0w1s = np.array([float(r["w0w1"]) for r in index], dtype=np.float64)
        # Compute nominal near-hit neighborhoods in exact physical grid units
        # when points lie on the 0.01 deg / 1 eps / 0.1 w0w1 lattice.
        theta_cdeg = np.rint(thetas * 100.0).astype(np.int64)
        eps_int = np.rint(epss).astype(np.int64)
        w_tenth = np.rint(w0w1s * 10.0).astype(np.int64)
        exact_lattice = (
            np.allclose(thetas, theta_cdeg / 100.0, atol=1e-12, rtol=0.0)
            and np.allclose(epss, eps_int, atol=1e-12, rtol=0.0)
            and np.allclose(w0w1s, w_tenth / 10.0, atol=1e-12, rtol=0.0)
        )
        if exact_lattice:
            H = (
                (np.abs(theta_cdeg[:, None] - theta_cdeg[None, :]) <= 2)
                & (np.abs(eps_int[:, None] - eps_int[None, :]) <= 1)
                & (w_tenth[:, None] == w_tenth[None, :])
            )
        else:
            H = (
                (np.abs(thetas[:, None] - thetas[None, :]) <= THETA_NEAR + TIE_TOL)
                & (np.abs(epss[:, None] - epss[None, :]) <= EPS_NEAR + TIE_TOL)
                & (np.abs(w0w1s[:, None] - w0w1s[None, :]) <= TIE_TOL)
            )
        return cls(names=names, thetas=thetas, epss=epss, w0w1s=w0w1s,
                   H_grid=H.astype(np.float64))


def nominal_near_mask(theta, eps, w0w1, grid: GridSpec) -> np.ndarray:
    """Boolean mask of grid templates z_i within the nominal physical window of a."""
    return (
        (np.abs(float(theta) - grid.thetas) <= THETA_NEAR + TIE_TOL)
        & (np.abs(float(eps) - grid.epss) <= EPS_NEAR + TIE_TOL)
        & (np.abs(float(w0w1) - grid.w0w1s) <= TIE_TOL)
    )


def score_transform(r: np.ndarray, family: str = "linear") -> np.ndarray:
    """Map raw Pearson correlations r to linear or profiled Gaussian scores."""
    arr = np.asarray(r, dtype=np.float64)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        raise ValueError("Expected finite 1D score array")
    if family == "linear":
        return arr.copy()
    if family == "profile":
        r_pos = np.clip(arr, 0.0, 1.0 - PROFILE_EPS)
        out = np.empty_like(r_pos)
        low = r_pos <= 0.5
        out[low] = -0.5 * np.log1p(-(r_pos[low] * r_pos[low]))
        high = ~low
        out[high] = -0.5 * (np.log(1.0 - r_pos[high]) + np.log1p(r_pos[high]))
        return out
    raise ValueError(f"Unknown score family: {family}")


def prior_masses(w0w1s: np.ndarray, prior_mode: str = "uniform") -> np.ndarray:
    """Prior probability mass per template."""
    n = len(w0w1s)
    if prior_mode == "uniform":
        return np.full(n, 1.0 / n, dtype=np.float64)
    if prior_mode == "equal_ratio":
        unique_w = sorted({round(float(w), 6) for w in w0w1s})
        counts = {w: sum(abs(float(x) - w) <= TIE_TOL for x in w0w1s) for w in unique_w}
        pi = np.array([1.0 / (len(unique_w) * counts[round(float(w), 6)]) for w in w0w1s],
                      dtype=np.float64)
        return pi / np.sum(pi)
    raise ValueError(f"Unknown prior_mode: {prior_mode}")


def top_k_indices(r: np.ndarray, k: int) -> list[int]:
    """Return top-K template indices sorted by (-r_i, i) for starter tie parity."""
    n = len(r)
    if not (1 <= k <= n):
        raise ValueError(f"k={k} out of bounds for n={n}")
    return sorted(range(n), key=lambda i: (-float(r[i]), i))[:k]


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    m = float(np.max(logits))
    shifted = logits - m
    exps = np.exp(shifted)
    total = float(np.sum(exps))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Non-positive or non-finite softmax normalizer")
    return exps / total


def full_posterior(r: np.ndarray, beta: float, family: str = "linear",
                   prior_mode: str = "uniform", w0w1s: np.ndarray | None = None) -> np.ndarray:
    """Full N-way posterior weights q^(N) under score family and inverse temperature."""
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError(f"Expected finite nonnegative beta, got {beta}")
    u = score_transform(r, family)
    if w0w1s is None:
        if prior_mode != "uniform":
            raise ValueError("w0w1s required for non-uniform prior_mode")
        pi = np.full(len(r), 1.0 / len(r), dtype=np.float64)
    else:
        pi = prior_masses(w0w1s, prior_mode)
    logits = np.log(pi) + float(beta) * (u - float(np.max(u)))
    return _stable_softmax(logits)


def topk_weights(r: np.ndarray, k: int, weighting: str, beta: float = 0.0,
                 family: str = "linear", prior_mode: str = "uniform",
                 w0w1s: np.ndarray | None = None) -> tuple[list[int], np.ndarray]:
    """Compute length-N weight vector supported on top-K indices S_K."""
    idx_k = top_k_indices(r, k)
    n = len(r)
    q_k = np.zeros(n, dtype=np.float64)
    if weighting == "uniform":
        q_sub = np.full(k, 1.0 / k, dtype=np.float64)
    elif weighting == "proportional":
        pos = np.maximum(np.asarray(r, dtype=np.float64)[idx_k], 0.0)
        total = float(np.sum(pos))
        if total > 0.0:
            q_sub = pos / total
        else:
            q_sub = np.full(k, 1.0 / k, dtype=np.float64)
    elif weighting == "exp":
        if not math.isfinite(beta) or beta < 0.0:
            raise ValueError(f"Expected finite nonnegative beta, got {beta}")
        u = score_transform(r, family)
        if w0w1s is None:
            if prior_mode != "uniform":
                raise ValueError("w0w1s required for non-uniform prior_mode")
            pi = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            pi = prior_masses(w0w1s, prior_mode)
        u_sub = u[idx_k]
        logits = np.log(pi[idx_k]) + float(beta) * (u_sub - float(np.max(u_sub)))
        q_sub = _stable_softmax(logits)
    else:
        raise ValueError(f"Unknown weighting: {weighting}")
    q_k[idx_k] = q_sub
    return idx_k, q_k


def decide_vote(idx_k: list[int], q_k: np.ndarray, grid: GridSpec) -> tuple[float, float, float]:
    """Ratio majority vote + conditional weighted means of theta and eps."""
    ratio_mass: dict[float, float] = {}
    ratio_best_rank: dict[float, int] = {}
    for rank, idx in enumerate(idx_k):
        w = float(grid.w0w1s[idx])
        ratio_mass[w] = ratio_mass.get(w, 0.0) + float(q_k[idx])
        if w not in ratio_best_rank:
            ratio_best_rank[w] = rank
    max_mass = max(ratio_mass.values())
    tied = [w for w, mass in ratio_mass.items() if max_mass - mass <= TIE_TOL]
    w_star = min(tied, key=lambda w: ratio_best_rank[w])
    members = [idx for idx in idx_k if abs(float(grid.w0w1s[idx]) - w_star) <= TIE_TOL]
    weights = np.array([float(q_k[idx]) for idx in members], dtype=np.float64)
    denom = float(np.sum(weights))
    if denom <= 0.0:
        best_idx = members[0]
        return float(grid.thetas[best_idx]), float(grid.epss[best_idx]), w_star
    theta_hat = float(np.sum(weights * grid.thetas[members]) / denom)
    eps_hat = float(np.sum(weights * grid.epss[members]) / denom)
    return theta_hat, eps_hat, w_star


def decide_window(r: np.ndarray, q_k: np.ndarray, grid: GridSpec) -> tuple[float, float, float, int]:
    """Joint expected near-hit utility over the 86 grid actions with deterministic tie breaks."""
    util = grid.H_grid @ q_k
    max_u = float(np.max(util))
    cand = [j for j in range(len(r)) if max_u - float(util[j]) <= TIE_TOL]
    max_q = max(float(q_k[j]) for j in cand)
    cand = [j for j in cand if max_q - float(q_k[j]) <= TIE_TOL]
    max_r = max(float(r[j]) for j in cand)
    cand = [j for j in cand if float(r[j]) == max_r]
    best_j = min(cand)
    return (
        float(grid.thetas[best_j]),
        float(grid.epss[best_j]),
        float(grid.w0w1s[best_j]),
        best_j,
    )


def action_rms_sigmas(theta: float, eps: float, w0w1: float,
                      q_full: np.ndarray, grid: GridSpec) -> tuple[float, float, float]:
    """Full-weight RMS distance from the returned action per coordinate."""
    t_var = max(0.0, float(np.sum(q_full * (grid.thetas - float(theta)) ** 2)))
    e_var = max(0.0, float(np.sum(q_full * (grid.epss - float(eps)) ** 2)))
    w_var = max(0.0, float(np.sum(q_full * (grid.w0w1s - float(w0w1)) ** 2)))
    return math.sqrt(t_var), math.sqrt(e_var), math.sqrt(w_var)


def near_hit_confidence(theta: float, eps: float, w0w1: float,
                        q_full: np.ndarray, grid: GridSpec) -> float:
    """Estimated probability that the generating template is within the nominal near window."""
    mask = nominal_near_mask(theta, eps, w0w1, grid)
    return float(np.sum(q_full[mask]))


def infer_from_scores(r: np.ndarray, grid: GridSpec, decision: str, weighting: str,
                      k: int, beta: float = 0.0, family: str = "linear",
                      prior_mode: str = "uniform", emit_sigma: bool = False) -> dict[str, float]:
    """Run one A2 inference rule on an 86-element correlation vector."""
    arr = np.asarray(r, dtype=np.float64)
    if arr.shape != (len(grid.names),) or not np.all(np.isfinite(arr)):
        raise ValueError("Expected finite correlation vector aligned to theory index")
    idx_k, q_k = topk_weights(
        arr, k=k, weighting=weighting, beta=beta, family=family,
        prior_mode=prior_mode, w0w1s=grid.w0w1s,
    )
    if decision == "window":
        theta, eps, w0w1, _ = decide_window(arr, q_k, grid)
    elif decision == "vote":
        theta, eps, w0w1 = decide_vote(idx_k, q_k, grid)
    else:
        raise ValueError(f"Unknown decision: {decision}")

    out: dict[str, float] = {"theta": theta, "eps": eps, "w0w1": w0w1}
    if emit_sigma:
        if weighting != "exp":
            raise ValueError("Full-weight RMS sigmas require a fitted exp/profile model")
        q_full = full_posterior(arr, beta=beta, family=family,
                                prior_mode=prior_mode, w0w1s=grid.w0w1s)
        ts, es, ws = action_rms_sigmas(theta, eps, w0w1, q_full, grid)
        out["theta_sigma"] = ts
        out["eps_sigma"] = es
        out["w0w1_sigma"] = ws
    return out


def fit_temperature(score_matrix: np.ndarray, targets: np.ndarray,
                    family: str = "linear", prior_mode: str = "uniform",
                    w0w1s: np.ndarray | None = None,
                    bounds: tuple[float, float] = BETA_BOUNDS) -> dict:
    """Fit single nonnegative inverse temperature by minimizing full 86-way NLL."""
    R = np.asarray(score_matrix, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    n_obs, n_cls = R.shape
    if y.shape != (n_obs,):
        raise ValueError("Target shape mismatch")
    U = np.vstack([score_transform(R[i], family) for i in range(n_obs)])
    U_shifted = U - np.max(U, axis=1, keepdims=True)
    if w0w1s is None:
        if prior_mode != "uniform":
            raise ValueError("w0w1s required for non-uniform prior_mode")
        pi = np.full(n_cls, 1.0 / n_cls, dtype=np.float64)
    else:
        pi = prior_masses(w0w1s, prior_mode)
    log_pi = np.log(pi)[None, :]
    row_idx = np.arange(n_obs)
    u_true = U_shifted[row_idx, y]

    def nll_and_grad(beta: float) -> tuple[float, float, float]:
        logits = log_pi + beta * U_shifted
        m = np.max(logits, axis=1, keepdims=True)
        shifted = logits - m
        exps = np.exp(shifted)
        sum_exp = np.sum(exps, axis=1)
        lse = m[:, 0] + np.log(sum_exp)
        nll = float(np.mean(lse - logits[row_idx, y]))
        q = exps / sum_exp[:, None]
        mean_u = np.sum(q * U_shifted, axis=1)
        grad = float(np.mean(mean_u - u_true))
        var_u = np.sum(q * (U_shifted - mean_u[:, None]) ** 2, axis=1)
        hess = float(np.mean(var_u))
        return nll, grad, hess

    lo, hi = float(bounds[0]), float(bounds[1])
    nll_lo, grad_lo, _ = nll_and_grad(lo)
    nll_hi, grad_hi, _ = nll_and_grad(hi)

    res = minimize_scalar(
        lambda b: nll_and_grad(b)[0],
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-8},
    )
    beta_hat = float(res.x)
    boundary = "interior"
    if grad_lo >= 0.0:
        beta_hat = lo
        boundary = "lower"
    elif grad_hi <= 0.0:
        beta_hat = hi
        boundary = "upper"
    else:
        # Refine strictly convex interior optimum via root of exact gradient
        beta_hat = float(brentq(lambda b: nll_and_grad(b)[1], lo, hi, xtol=1e-12, rtol=1e-12))

    nll_opt, grad_opt, hess_opt = nll_and_grad(beta_hat)
    # Cross-check against endpoints and bounded optimizer
    candidates = [(nll_opt, beta_hat, boundary), (nll_lo, lo, "lower"),
                  (nll_hi, hi, "upper"), (float(res.fun), float(res.x), "bounded_opt")]
    best_nll, best_beta, best_status = min(candidates, key=lambda x: x[0])
    if best_status in ("lower", "upper") and best_nll + 1e-12 < nll_opt:
        beta_hat = best_beta
        boundary = best_status
        nll_opt, grad_opt, hess_opt = nll_and_grad(beta_hat)

    return {
        "family": family,
        "prior_mode": prior_mode,
        "bounds": [lo, hi],
        "beta": beta_hat,
        "boundary": boundary,
        "nll": nll_opt,
        "nll_at_zero": nll_lo,
        "nll_at_upper": nll_hi,
        "grad_at_opt": grad_opt,
        "hess_at_opt": hess_opt,
        "minimize_scalar_beta": float(res.x),
        "minimize_scalar_nll": float(res.fun),
        "n_obs": int(n_obs),
    }

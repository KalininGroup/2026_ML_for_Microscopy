"""Evaluation: metrics, step-grouped (nested) cross-validation, bootstrap, rule scan.

All resampling is done over *steps* (choice problems). When several agents answer the
same step, that step — with every agent's answer — sits in one fold.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import rankdata

from . import choice

UNIFORM_LOGP = -np.log(20.0)


# --------------------------------------------------------------------------- metrics
def decision_scores(logp: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-decision scores from log-probabilities (..., T, C) and choices (..., T)."""
    chosen = np.take_along_axis(logp, y[..., None], axis=-1)[..., 0]
    # rank 1.0 = model's favourite, 0.0 = model's least favourite (ties averaged)
    rank = (rankdata(logp, axis=-1) - 1) / (logp.shape[-1] - 1)
    order = (-logp).argsort(-1).argsort(-1)  # 0 = top prediction
    place = np.take_along_axis(order, y[..., None], axis=-1)[..., 0]
    return {
        "logp": chosen,
        "top1": (place == 0).astype(float),
        "top3": (place < 3).astype(float),
        "rank": np.take_along_axis(rank, y[..., None], axis=-1)[..., 0],
    }


def summarise(scores: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: float(np.mean(v)) for k, v in scores.items()}


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 10000, seed: int = 0,
                      level: float = 0.95) -> tuple[float, float, float]:
    """Mean and percentile interval (95 % by default), resampling the entries (= steps) of ``values``."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(1)
    tail = 100 * (1 - level) / 2
    return float(values.mean()), float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))


# --------------------------------------------------------------------- cross-validation
def grouped_folds(groups: np.ndarray, k: int, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """K folds over unique group ids; rows sharing a group never straddle train/test."""
    groups = np.asarray(groups)
    unique = rng.permutation(np.unique(groups))
    folds = []
    for part in np.array_split(unique, k):
        test = np.isin(groups, part)
        folds.append((np.flatnonzero(~test), np.flatnonzero(test)))
    return folds


def expand_grid(grid: dict[str, list]) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


# A design may be one (T, C, F) array or a dict {name: array} of alternative feature
# representations of the same candidates. For a dict, the representation is a
# hyper-parameter ("rep") and is chosen exactly like the ridge penalty: by grouped CV
# on training rows only (decision D-026).
REP_KEY = "rep"


def _take(x, idx):
    return {k: v[idx] for k, v in x.items()} if isinstance(x, dict) else x[idx]


def _dims(x) -> tuple[int, int]:
    first = next(iter(x.values())) if isinstance(x, dict) else x
    return first.shape[0], first.shape[1]


def _with_rep(x, grid: dict[str, list]) -> dict[str, list]:
    if isinstance(x, dict) and REP_KEY not in grid:
        return {REP_KEY: list(x), **grid}
    return grid


def _resolve(x, hyper: dict):
    """Design matrix and fit arguments for one hyper-parameter combination."""
    if isinstance(x, dict):
        return x[hyper[REP_KEY]], {k: v for k, v in hyper.items() if k != REP_KEY}
    return x, hyper


def _fit_predict(x, y, train, test, mode, hyper):
    x, fit_args = _resolve(x, hyper)
    scaler = choice.Standardiser.fit(x[train])
    coef = choice.fit(scaler.transform(x[train]), y[:, train], mode=mode, **fit_args)
    return choice.log_probs(scaler.transform(x[test]), coef), coef, scaler


def select_hyper(x, y, groups, mode, grid, inner_k, rng) -> dict:
    """Pick hyper-parameters by step-grouped CV log-likelihood on the given rows only.

    All combinations are scored on the same folds. Ties go to the first combination in
    grid order.
    """
    combos = expand_grid(_with_rep(x, grid))
    if len(combos) == 1:
        return combos[0]
    folds = grouped_folds(groups, inner_k, rng)
    totals = np.zeros(len(combos))
    for train, test in folds:
        for i, hyper in enumerate(combos):
            logp, _, _ = _fit_predict(x, y, train, test, mode, hyper)
            totals[i] += decision_scores(logp, y[:, test])["logp"].sum()
    return combos[int(np.argmax(totals))]


def nested_cv(
    x: np.ndarray,
    y: np.ndarray,
    mode: str,
    grid: dict[str, list],
    outer_k: int = 5,
    inner_k: int = 4,
    repeats: int = 5,
    seed: int = 0,
) -> dict:
    """Out-of-fold log-probabilities with hyper-parameters tuned inside each training fold.

    Returns ``logp`` of shape (repeats, A, T, C) and the hyper-parameters chosen per fold.
    The same ``seed`` gives identical outer and inner folds for every model and every
    design, so models can be compared decision by decision. ``x`` may be a dict of
    alternative representations; the choice among them is then made inside each
    training fold and the test fold never takes part in it.
    """
    y = np.atleast_2d(y)
    n_steps, n_cand = _dims(x)
    steps = np.arange(n_steps)
    out = np.zeros((repeats,) + y.shape + (n_cand,))
    chosen = []
    for r in range(repeats):
        outer_rng = np.random.default_rng([seed, r])
        inner_rng = np.random.default_rng([seed, r, 1])
        for train, test in grouped_folds(steps, outer_k, outer_rng):
            hyper = select_hyper(_take(x, train), y[:, train], steps[train], mode, grid, inner_k, inner_rng)
            logp, _, _ = _fit_predict(x, y, train, test, mode, hyper)
            out[r][:, test] = logp
            chosen.append(hyper)
    return {"logp": out, "hyper": chosen}


def fit_full(x, y, mode, grid, inner_k=4, seed=0, groups=None):
    """Tune on all given steps, refit on all of them. Returns coef, scaler, hyper."""
    y = np.atleast_2d(y)
    groups = np.arange(_dims(x)[0]) if groups is None else groups
    hyper = select_hyper(x, y, groups, mode, grid, inner_k, np.random.default_rng([seed, 99]))
    design, fit_args = _resolve(x, hyper)
    scaler = choice.Standardiser.fit(design)
    coef = choice.fit(scaler.transform(design), y, mode=mode, **fit_args)
    return coef, scaler, hyper


def bootstrap_coefficients(x, y, mode, grid, n_boot=300, inner_k=4, seed=0) -> np.ndarray:
    """Refit the whole pipeline (scaling, tuning, fitting) on resampled steps.

    Coefficients are reported on the scale of the *full-sample* standardisation so
    that resamples are comparable. Shape (n_boot, A, F).
    """
    if isinstance(x, dict):
        raise TypeError("coefficients of different representations are not comparable; pass one design")
    y = np.atleast_2d(y)
    n_steps = x.shape[0]
    reference = choice.Standardiser.fit(x)
    rng = np.random.default_rng([seed, 7])
    draws = []
    for b in range(n_boot):
        idx = rng.integers(0, n_steps, n_steps)
        coef, scaler, _ = fit_full(x[idx], y[:, idx], mode, grid, inner_k, seed=seed + b, groups=idx)
        draws.append(coef * reference.scale / scaler.scale)
    return np.array(draws)


# ------------------------------------------------------------------- single-rule scan
def rule_scan(features: dict[str, np.ndarray], y: np.ndarray) -> list[dict]:
    """Score the rules "pick the candidate with the largest / smallest f" for every f."""
    rows = []
    t_idx = np.arange(len(y))
    for name, values in features.items():
        rank = ((rankdata(values, axis=1) - 1) / (values.shape[1] - 1))[t_idx, y]
        rows.append({
            "feature": name,
            "mean_rank": float(rank.mean()),
            "hits_max": int((values.argmax(1) == y).sum()),
            "hits_min": int((values.argmin(1) == y).sum()),
        })
    return rows


def rule_scan_null(features: dict[str, np.ndarray], n_draws: int = 5000, seed: int = 0) -> dict[str, np.ndarray]:
    """Distribution of the *best* rule in the scan when choices are uniformly random.

    The whole scan is repeated for each random label vector, so the result accounts
    for having searched over all features and both directions.
    """
    values = np.stack(list(features.values()))          # (K, T, C)
    n_steps, n_cand = values.shape[1:]
    ranks = (rankdata(values, axis=2) - 1) / (n_cand - 1)
    arg_hi, arg_lo = values.argmax(2), values.argmin(2)  # (K, T)
    rng = np.random.default_rng(seed)
    best_hits = np.empty(n_draws, dtype=int)
    best_rank_dev = np.empty(n_draws)
    t_idx = np.arange(n_steps)
    for i in range(n_draws):
        y = rng.integers(0, n_cand, n_steps)
        hits = np.maximum((arg_hi == y).sum(1), (arg_lo == y).sum(1))
        best_hits[i] = hits.max()
        best_rank_dev[i] = np.abs(ranks[:, t_idx, y].mean(1) - 0.5).max()
    return {"best_hits": best_hits, "best_rank_dev": best_rank_dev}


# ------------------------------------------------------------- chronological evaluation
def rolling_origin(
    x: np.ndarray,
    y: np.ndarray,
    mode: str,
    grid: dict[str, list],
    first_test: int = 30,
    block: int = 10,
    inner_k: int = 4,
    seed: int = 0,
) -> dict:
    """Forecast each block of ``block`` steps from all earlier steps only.

    Train on steps [0, s), predict [s, s + block), for s = first_test, first_test + block, ...
    Hyper-parameters are tuned by grouped CV inside [0, s). Returns ``logp`` of shape
    (A, n_test, C) for the test steps in chronological order and the test step indices.
    """
    y = np.atleast_2d(y)
    n_steps = _dims(x)[0]
    steps = np.arange(n_steps)
    out, test_steps, hypers = [], [], []
    for start in range(first_test, n_steps, block):
        train = steps[:start]
        test = steps[start:min(start + block, n_steps)]
        hyper = select_hyper(_take(x, train), y[:, train], train, mode, grid, inner_k,
                             np.random.default_rng([seed, start]))
        logp, _, _ = _fit_predict(x, y, train, test, mode, hyper)
        out.append(logp)
        test_steps.append(test)
        hypers.append(hyper)
    return {"logp": np.concatenate(out, axis=1), "steps": np.concatenate(test_steps), "hyper": hypers}

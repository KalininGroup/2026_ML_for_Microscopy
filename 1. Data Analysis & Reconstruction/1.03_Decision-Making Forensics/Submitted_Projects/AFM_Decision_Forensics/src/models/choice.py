"""Softmax choice model (conditional logit): fitting, penalty selection, cross-validation, metrics and tests.

Arrays are shaped (steps, candidates, features); `chosen` holds the picked candidate per step."""

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import KFold

PENALTY = 1.0  # default L2 penalty

FitPredict = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""Takes (train_steps, test_steps), fits on the train steps, returns scores for the test steps."""


def fit_weights(X: np.ndarray, chosen: np.ndarray, penalty: float = 1.0) -> np.ndarray:
    """Maximum-likelihood weights with an L2 penalty that keeps them finite on few decisions."""
    steps = np.arange(len(chosen))
    picked = X[steps, chosen]

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        scores = X @ w
        log_p = scores - logsumexp(scores, axis=1, keepdims=True)
        expected = np.einsum("sc,scf->sf", np.exp(log_p), X)
        nll = -log_p[steps, chosen].sum() + 0.5 * penalty * w @ w
        return nll, -(picked - expected).sum(axis=0) + penalty * w

    return minimize(loss, np.zeros(X.shape[2]), jac=True, method="L-BFGS-B").x


def bootstrap_weights(X: np.ndarray, chosen: np.ndarray, penalty: float = 1.0,
                      n: int = 200, seed: int = 0) -> np.ndarray:
    """Weights refitted on steps resampled with replacement, shape (n, features)."""
    rng = np.random.default_rng(seed)
    samples = (rng.integers(0, len(chosen), len(chosen)) for _ in range(n))
    return np.array([fit_weights(X[s], chosen[s], penalty) for s in samples])


def formula(X: np.ndarray, chosen: np.ndarray, penalty: float = 1.0) -> FitPredict:
    return lambda train, test: X[test] @ fit_weights(X[train], chosen[train], penalty)


PENALTY_GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def select_penalty(X: np.ndarray, chosen: np.ndarray, grid=PENALTY_GRID, folds: int = 5) -> float:
    """Penalty with the best inner cross-validated log-likelihood; uses only the steps it is given."""
    scores = np.zeros(len(grid))
    for train, test in KFold(folds, shuffle=True, random_state=123).split(np.arange(len(chosen))):
        for k, penalty in enumerate(grid):
            s = X[test] @ fit_weights(X[train], chosen[train], penalty)
            scores[k] += (s[np.arange(len(test)), chosen[test]] - logsumexp(s, axis=1)).sum()
    return grid[int(np.argmax(scores))]


def nested_formula(X: np.ndarray, chosen: np.ndarray, picked_penalties: list[float] | None = None) -> FitPredict:
    """Formula whose penalty is chosen inside each training fold (nested CV): no tuning on test steps."""
    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        penalty = select_penalty(X[train], chosen[train])
        if picked_penalties is not None:
            picked_penalties.append(penalty)
        return X[test] @ fit_weights(X[train], chosen[train], penalty)

    return fit_predict


def permutation_weights(X: np.ndarray, penalty: float, n: int = 200, seed: int = 0) -> np.ndarray:
    """Weights fitted to `n` random agents choosing among the same candidates, shape (n, features)."""
    rng = np.random.default_rng(seed)
    return np.array([fit_weights(X, rng.integers(0, X.shape[1], X.shape[0]), penalty) for _ in range(n)])


def permutation_p(observed: np.ndarray, null: np.ndarray) -> np.ndarray:
    """Two-sided p-value per weight: share of random agents with an |weight| at least as large."""
    return (1 + (np.abs(null) >= np.abs(observed)).sum(axis=0)) / (1 + len(null))


def evidence_count(X_raw: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """Per feature, how many picks carry information: for sparse features (one value in > 80 % of
    candidates) the number of picks away from that value, else the number of steps (always enough)."""
    counts = np.full(X_raw.shape[2], len(chosen), dtype=float)
    picked = X_raw[np.arange(len(chosen)), chosen]
    for j in range(X_raw.shape[2]):
        values, freq = np.unique(X_raw[:, :, j], return_counts=True)
        if freq.max() / freq.sum() > 0.8:
            counts[j] = np.sum(picked[:, j] != values[freq.argmax()])
    return counts


def best_single_feature(values: np.ndarray, chosen: np.ndarray, names: list[str],
                        picked_names: list[str]) -> FitPredict:
    """Fit-predict function picking the highest or lowest value of the best single feature on the training steps.

    The chosen feature of each fold is appended to `picked_names`."""
    options = [(sign, j) for j in range(values.shape[2]) for sign in (1, -1)]

    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        hits = [pick_metrics(sign * values[train, :, j], chosen[train])["top1"].mean() for sign, j in options]
        sign, j = options[int(np.argmax(hits))]
        picked_names.append(f"{names[j]} {'↑' if sign > 0 else '↓'}")
        return sign * values[test, :, j]

    return fit_predict


def pick_metrics(scores: np.ndarray, chosen: np.ndarray) -> dict[str, np.ndarray]:
    """Per step: top-1 hit, top-3 hit and rank (1 = best) of the picked candidate; ties count fractionally."""
    own = scores[np.arange(len(chosen)), chosen][:, None]
    higher = (scores > own).sum(axis=1)
    tied = (scores == own).sum(axis=1)  # includes the picked candidate itself
    return {
        "top1": np.where(higher == 0, 1 / tied, 0.0),
        "top3": np.clip((3 - higher) / tied, 0, 1),
        "rank": higher + (tied + 1) / 2,
    }


def log_likelihood(scores: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """Per-step log probability of the picked candidate under softmax(scores); random = log(1/20)."""
    log_p = scores - logsumexp(scores, axis=-1, keepdims=True)
    return log_p[..., np.arange(len(chosen)), chosen] if log_p.ndim == 3 else log_p[np.arange(len(chosen)), chosen]


def cross_validate(fit_predict: FitPredict, n_steps: int, folds: int = 5, repeats: int = 3) -> np.ndarray:
    """Out-of-fold scores from repeated k-fold over steps, shape (repeats, steps, candidates)."""
    runs = []
    for seed in range(repeats):
        parts = {}
        for train, test in KFold(folds, shuffle=True, random_state=seed).split(np.arange(n_steps)):
            parts |= dict(zip(test, fit_predict(train, test)))
        runs.append(np.stack([parts[s] for s in range(n_steps)]))
    return np.stack(runs)


def cv_metrics(oof_scores: np.ndarray, chosen: np.ndarray) -> dict[str, np.ndarray]:
    """Per-step metrics averaged over the cross-validation repeats."""
    per_repeat = [pick_metrics(scores, chosen) for scores in oof_scores]
    return {key: np.mean([m[key] for m in per_repeat], axis=0) for key in per_repeat[0]}


def interval(per_step: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95 % bootstrap interval over steps."""
    rng = np.random.default_rng(seed)
    means = per_step[rng.integers(0, len(per_step), (n, len(per_step)))].mean(axis=1)
    return per_step.mean(), *np.percentile(means, [2.5, 97.5])

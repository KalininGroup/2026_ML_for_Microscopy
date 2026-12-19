"""Term selection for compact formulas (forward and backward), scored by inner cross-validated likelihood."""

from collections.abc import Callable

import numpy as np
from scipy.special import logsumexp
from sklearn.model_selection import KFold

from src.models.choice import fit_weights, select_penalty

MIN_GAIN = 0.01   # nats per step a term must add to enter (forward selection)
TOLERANCE = 0.01  # nats per step from the best path score (backward selection)


def inner_loglik(X: np.ndarray, chosen: np.ndarray, penalty: float, folds: int = 5) -> float:
    """Mean cross-validated log-likelihood per step."""
    total = 0.0
    for train, test in KFold(folds, shuffle=True, random_state=99).split(np.arange(len(chosen))):
        s = X[test] @ fit_weights(X[train], chosen[train], penalty)
        total += (s[np.arange(len(test)), chosen[test]] - logsumexp(s, axis=1)).sum()
    return total / len(chosen)


def forward_select(X: np.ndarray, chosen: np.ndarray, names: list[str],
                   min_gain: float = MIN_GAIN) -> tuple[list[int], float]:
    """Indices of the selected terms and the penalty: adds the best term while it gains at least `min_gain`."""
    penalty = select_penalty(X, chosen)
    current: list[int] = []
    score = np.log(1 / X.shape[1])  # empty model = random choice
    while len(current) < len(names):
        trials = [(inner_loglik(X[:, :, current + [j]], chosen, penalty), j)
                  for j in range(len(names)) if j not in current]
        best, add = max(trials)
        if best - score < min_gain:
            break
        current.append(add)
        score = best
    if not current:
        current = [int(np.argmax([inner_loglik(X[:, :, [j]], chosen, penalty) for j in range(len(names))]))]
    return current, penalty


def backward_select(X: np.ndarray, chosen: np.ndarray, names: list[str]) -> tuple[list[int], float]:
    """Indices of the selected terms and the penalty: smallest subset within TOLERANCE of the best."""
    penalty = select_penalty(X, chosen)
    current = list(range(len(names)))
    path = [(list(current), inner_loglik(X, chosen, penalty))]
    while len(current) > 1:
        trials = [(inner_loglik(X[:, :, [k for k in current if k != j]], chosen, penalty), j) for j in current]
        score, drop = max(trials)
        current = [k for k in current if k != drop]
        path.append((list(current), score))
    best = max(score for _, score in path)
    return min((subset for subset, score in path if score >= best - TOLERANCE), key=len), penalty


def selected_formula(X: np.ndarray, chosen: np.ndarray, names: list[str],
                     picked: list[list[str]]) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Fit-predict function that runs forward selection on each training fold; selected names go to `picked`."""
    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        subset, penalty = forward_select(X[train], chosen[train], names)
        picked.append([names[k] for k in subset])
        return X[test][:, :, subset] @ fit_weights(X[train][:, :, subset], chosen[train], penalty)

    return fit_predict

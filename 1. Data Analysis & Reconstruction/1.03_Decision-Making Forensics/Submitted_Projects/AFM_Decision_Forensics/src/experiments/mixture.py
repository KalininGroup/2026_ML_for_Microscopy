"""Fits a two-component mixture of choice models by EM and compares it with a single model."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from src.data.feature_table import chosen_of, design, load_table
from src.data.loading import SHORT, TRACES
from src.experiments.common import save_and_print
from src.features.sets import LINEAR
from src.models.choice import cross_validate, cv_metrics, fit_weights, interval, log_likelihood
from src.models.standardize import Standardizer

PENALTY = 3.0


def weighted_fit(X: np.ndarray, chosen: np.ndarray, weights: np.ndarray, start: np.ndarray) -> np.ndarray:
    steps = np.arange(len(chosen))
    picked = X[steps, chosen]

    def loss(w):
        s = X @ w
        log_p = s - logsumexp(s, axis=1, keepdims=True)
        expected = np.einsum("sc,scf->sf", np.exp(log_p), X)
        return (-(weights * log_p[steps, chosen]).sum() + 0.5 * PENALTY * w @ w,
                -(weights[:, None] * (picked - expected)).sum(axis=0) + PENALTY * w)

    return minimize(loss, start, jac=True, method="L-BFGS-B").x


def fit_mixture(X: np.ndarray, chosen: np.ndarray, restarts: int = 5, iterations: int = 60):
    best = None
    for seed in range(restarts):
        rng = np.random.default_rng(seed)
        r = rng.uniform(0.2, 0.8, len(chosen))
        w1 = w2 = np.zeros(X.shape[2])
        for _ in range(iterations):
            w1, w2 = weighted_fit(X, chosen, r, w1), weighted_fit(X, chosen, 1 - r, w2)
            pi = r.mean()
            p1 = softmax(X @ w1, axis=1)[np.arange(len(chosen)), chosen]
            p2 = softmax(X @ w2, axis=1)[np.arange(len(chosen)), chosen]
            r = pi * p1 / (pi * p1 + (1 - pi) * p2)
        ll = np.log(pi * p1 + (1 - pi) * p2).sum()
        if best is None or ll > best[0]:
            best = (ll, pi, w1, w2)
    return best[1:]


def mixture_scores(X_test: np.ndarray, pi: float, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """Log-probabilities of the mixture, usable as scores."""
    return np.log(pi * softmax(X_test @ w1, axis=1) + (1 - pi) * softmax(X_test @ w2, axis=1))


def main() -> None:
    table = load_table()
    Z = Standardizer(table).transform(table)
    rows = []
    for trace in TRACES:
        m = (table["trace"] == trace).to_numpy()
        X, chosen = design(Z[m], LINEAR), chosen_of(table, trace)
        single = cross_validate(lambda tr, te: X[te] @ fit_weights(X[tr], chosen[tr], PENALTY), len(chosen), repeats=1)
        mix = cross_validate(lambda tr, te: mixture_scores(X[te], *fit_mixture(X[tr], chosen[tr])), len(chosen), repeats=1)
        res = {k: cv_metrics(v, chosen) | {"loglik": log_likelihood(v, chosen).mean(axis=0)}
               for k, v in {"single": single, "mixture": mix}.items()}
        pi, w1, w2 = fit_mixture(X, chosen)
        d1, dl = (interval(res["mixture"][k] - res["single"][k]) for k in ("top1", "loglik"))
        rows.append({"trace": SHORT[trace], "top1_single": res["single"]["top1"].mean(),
                     "top1_mixture": res["mixture"]["top1"].mean(), "d_loglik": f"{dl[0]:+.3f} [{dl[1]:+.3f}, {dl[2]:+.3f}]",
                     "pi": min(pi, 1 - pi), "weight_corr": np.corrcoef(w1, w2)[0, 1]})
        print(rows[-1], flush=True)
    save_and_print(pd.DataFrame(rows), "mixture")


if __name__ == "__main__":
    main()

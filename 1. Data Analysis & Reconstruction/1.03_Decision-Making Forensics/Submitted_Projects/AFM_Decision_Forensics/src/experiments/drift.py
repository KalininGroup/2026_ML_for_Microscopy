"""Compares first-half → second-half prediction with random halves, to detect preference drift."""

import numpy as np
import pandas as pd

from src.data.feature_table import chosen_of, design, load_table, standardized
from src.data.loading import SHORT, TRACES
from src.experiments.common import save_and_print
from src.features.sets import ROUND2, WALL_SHAPE
from src.models.choice import fit_weights, log_likelihood, pick_metrics

FEATURES = ROUND2 + WALL_SHAPE
PENALTY = 3.0  # the value nested CV picked for the GPT runs


def half_scores(X: np.ndarray, chosen: np.ndarray, train: np.ndarray, test: np.ndarray) -> tuple[float, float]:
    s = X[test] @ fit_weights(X[train], chosen[train], PENALTY)
    return pick_metrics(s, chosen[test])["top1"].mean(), log_likelihood(s, chosen[test]).mean()


def main() -> None:
    table = load_table()
    z = standardized(table, FEATURES)
    rng = np.random.default_rng(0)
    rows = []
    for trace in TRACES:
        X, chosen = design(z[table["trace"] == trace], FEATURES), chosen_of(table, trace)
        first, second = np.arange(50), np.arange(50, 100)
        ordered = [half_scores(X, chosen, a, b) for a, b in ((first, second), (second, first))]
        shuffled = []
        for _ in range(50):
            perm = rng.permutation(100)
            shuffled += [half_scores(X, chosen, perm[:50], perm[50:]), half_scores(X, chosen, perm[50:], perm[:50])]
        w1, w2 = fit_weights(X[first], chosen[first], PENALTY), fit_weights(X[second], chosen[second], PENALTY)
        ll_ordered, ll_random = np.mean([o[1] for o in ordered]), np.array([s[1] for s in shuffled])
        rows.append({"trace": SHORT[trace],
                     "top1_ordered": np.mean([o[0] for o in ordered]), "top1_random": np.mean([s[0] for s in shuffled]),
                     "loglik_ordered": ll_ordered, "loglik_random": ll_random.mean(),
                     "p_drift": (ll_random <= ll_ordered).mean(),  # share of random splits doing as badly
                     "weight_corr_halves": np.corrcoef(w1, w2)[0, 1]})
    save_and_print(pd.DataFrame(rows), "drift")


if __name__ == "__main__":
    main()

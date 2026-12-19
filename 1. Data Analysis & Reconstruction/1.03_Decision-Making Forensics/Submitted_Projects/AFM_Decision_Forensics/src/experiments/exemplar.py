"""Evaluates exemplar models (similarity to earlier picks, in feature and pixel space) against the full model."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from src.data.feature_table import chosen_of, design, load_table
from src.data.loading import SHORT, TRACES
from src.experiments.common import save_and_print
from src.features.sets import POOL
from src.models.black_box import window_pixels
from src.models.choice import cross_validate, cv_metrics, nested_formula
from src.models.standardize import Standardizer


def exemplar_similarity(F: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """(steps, candidates): mean similarity of each candidate to the picks of all earlier steps (0 at step 0)."""
    picked = F[np.arange(len(chosen)), chosen]
    sim = np.zeros(F.shape[:2])
    for t in range(1, len(chosen)):
        sim[t] = (F[t] @ picked[:t].T).mean(axis=1)
    return sim


def beta_model(S: np.ndarray, chosen: np.ndarray):
    def fit_predict(train, test):
        def nll(beta):
            s = beta * S[train]
            return -(s[np.arange(len(train)), chosen[train]] - logsumexp(s, axis=1)).sum()
        beta = minimize_scalar(nll, bounds=(0, 50), method="bounded").x
        return beta * S[test]
    return fit_predict


def main() -> None:
    table = load_table()
    Z = Standardizer(table).transform(table)
    pixels = window_pixels(table["row"].to_numpy(), table["col"].to_numpy()).reshape(len(table), -1)
    pixels = (pixels - pixels.mean(axis=1, keepdims=True)) / (pixels.std(axis=1, keepdims=True) + 1e-9)
    rows = []
    for trace in TRACES:
        m = (table["trace"] == trace).to_numpy()
        chosen = chosen_of(table, trace)
        X = design(Z[m], POOL)
        Fz = X / np.sqrt(X.shape[2])                           # feature-space similarity (dot product)
        Fp = pixels[m].reshape(100, 20, -1) / pixels.shape[1]  # pixel correlation
        results = {"full model": cross_validate(nested_formula(X, chosen), 100),
                   "exemplar (features)": cross_validate(beta_model(exemplar_similarity(Fz, chosen), chosen), 100),
                   "exemplar (pixels)": cross_validate(beta_model(exemplar_similarity(Fp, chosen), chosen), 100)}
        row = {"trace": SHORT[trace]}
        for name, oof in results.items():
            met = cv_metrics(oof, chosen)
            row[name] = met["top1"].mean()
        rows.append(row)
        print(row, flush=True)
    save_and_print(pd.DataFrame(rows), "exemplar")


if __name__ == "__main__":
    main()

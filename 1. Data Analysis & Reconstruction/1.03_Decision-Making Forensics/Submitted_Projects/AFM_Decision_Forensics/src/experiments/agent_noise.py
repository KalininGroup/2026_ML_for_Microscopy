"""Checks the full model's stability across fold splits, compares it with gradient boosting, and fits a lapse rate."""

import pickle

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.model_selection import KFold

from src.data.feature_table import chosen_of, design, load_table
from src.data.loading import RESULTS, SHORT, TRACES
from src.experiments.common import save_and_print
from src.features.sets import LINEAR, POOL
from src.models.black_box import boosting
from src.models.choice import cross_validate, cv_metrics, nested_formula
from src.models.standardize import Standardizer


def cross_validate_seeded(fit_predict, n_steps: int, seed: int) -> np.ndarray:
    parts = {}
    for train, test in KFold(5, shuffle=True, random_state=seed).split(np.arange(n_steps)):
        parts |= dict(zip(test, fit_predict(train, test)))
    return np.stack([parts[s] for s in range(n_steps)])[None]


def lapse_rate(probabilities: np.ndarray, chosen: np.ndarray) -> float:
    p = probabilities[np.arange(len(chosen)), chosen]
    result = minimize_scalar(lambda e: -np.log((1 - e) * p + e / 20).sum(), bounds=(0, 1), method="bounded")
    return result.x


def main() -> None:
    table = load_table()
    Z = Standardizer(table).transform(table)
    saved = pickle.loads((RESULTS / "final" / "_results.pkl").read_bytes())
    rows = []
    for trace in TRACES:
        m = (table["trace"] == trace).to_numpy()
        chosen = chosen_of(table, trace)
        X = design(Z[m], POOL)
        seeds = [cv_metrics(cross_validate_seeded(nested_formula(X, chosen), len(chosen), s), chosen)["top1"].mean()
                 for s in range(10, 15)]
        boost = cv_metrics(cross_validate(boosting(design(Z[m], LINEAR), chosen), len(chosen)), chosen)["top1"].mean()
        oof = saved[trace]["oof"]["full model (21 terms)"]
        eps = np.mean([lapse_rate(softmax(o, axis=1), chosen) for o in oof])
        rows.append({"trace": SHORT[trace], "full_model_top1_seeds_mean": np.mean(seeds), "seeds_min": min(seeds),
                     "seeds_max": max(seeds), "boosting_15_features": boost, "lapse_rate": eps})
        print(rows[-1], flush=True)
    save_and_print(pd.DataFrame(rows), "agent_noise")


if __name__ == "__main__":
    main()

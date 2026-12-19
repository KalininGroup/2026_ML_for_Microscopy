"""Compares one formula pooled over the three GPT runs with one formula per run."""

import numpy as np
import pandas as pd

from src.data.feature_table import chosen_of, design, load_table
from src.data.loading import GPT_TRACES, SHORT
from src.experiments.common import save_and_print
from src.features.sets import POOL
from src.models.choice import cross_validate, cv_metrics, nested_formula
from src.models.standardize import Standardizer


def main() -> None:
    table = load_table()
    Z = Standardizer(table).transform(table)
    X = np.concatenate([design(Z[(table["trace"] == t).to_numpy()], POOL) for t in GPT_TRACES])
    chosen = np.concatenate([chosen_of(table, t) for t in GPT_TRACES])
    run = np.repeat(np.arange(len(GPT_TRACES)), 100)
    pooled = cv_metrics(cross_validate(nested_formula(X, chosen), len(chosen)), chosen)["top1"]
    rows = []
    for k, trace in enumerate(GPT_TRACES):
        own = cv_metrics(cross_validate(nested_formula(X[run == k], chosen[run == k]), 100), chosen[run == k])["top1"]
        rows.append({"trace": SHORT[trace], "pooled_formula_top1": pooled[run == k].mean(), "own_formula_top1": own.mean()})
    rows.append({"trace": "all GPT", "pooled_formula_top1": pooled.mean(),
                 "own_formula_top1": np.mean([r["own_formula_top1"] for r in rows])})
    save_and_print(pd.DataFrame(rows), "pooled_gpt")


if __name__ == "__main__":
    main()

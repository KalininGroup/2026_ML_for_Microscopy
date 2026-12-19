"""Helpers shared by the experiments: output folder, formula metrics and paired comparison of feature sets."""

import numpy as np
import pandas as pd

from src.data.feature_table import chosen_of, design, standardized
from src.data.loading import RESULTS, SHORT, TRACES
from src.models.choice import PENALTY, cross_validate, cv_metrics, formula, interval, log_likelihood

OUT = RESULTS / "experiments"


def formula_metrics(X: np.ndarray, chosen: np.ndarray, penalty: float = PENALTY) -> dict[str, np.ndarray]:
    """Per-step cross-validated top-1, top-3, rank and log-likelihood of the formula on features X."""
    oof = cross_validate(formula(X, chosen, penalty), len(chosen))
    return cv_metrics(oof, chosen) | {"loglik": log_likelihood(oof, chosen).mean(axis=0)}


def compare_feature_sets(table: pd.DataFrame, sets: dict[str, list[str]], traces=TRACES,
                         penalty: float = PENALTY) -> pd.DataFrame:
    """Formula accuracy per feature set and its paired difference to the first set, per trace."""
    columns = sorted({f for features in sets.values() for f in features})
    z = standardized(table, columns)
    base = next(iter(sets))
    rows = []
    for trace in traces:
        m = table["trace"] == trace
        chosen = chosen_of(table, trace)
        res = {name: formula_metrics(design(z[m], features), chosen, penalty) for name, features in sets.items()}
        for name, r in res.items():
            d_top1 = interval(r["top1"] - res[base]["top1"])
            d_ll = interval(r["loglik"] - res[base]["loglik"])
            rows.append({"trace": SHORT[trace], "set": name, "top1": r["top1"].mean(), "loglik": r["loglik"].mean(),
                         "d_top1": d_top1[0], "d_top1_ci": f"[{d_top1[1]:+.2f}, {d_top1[2]:+.2f}]",
                         "d_loglik": d_ll[0], "d_loglik_ci": f"[{d_ll[1]:+.2f}, {d_ll[2]:+.2f}]"})
    return pd.DataFrame(rows)


def save_and_print(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    print(df.round(3).to_string(index=False))

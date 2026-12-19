"""Counts how often each term is selected over bootstrap resamples and across selection thresholds."""

from multiprocessing import Pool

import numpy as np
import pandas as pd

from src.data.feature_table import chosen_of, design, load_table
from src.data.loading import GPT_TRACES, SHORT
from src.experiments.common import OUT, save_and_print
from src.features.sets import POOL
from src.models.selection import forward_select
from src.models.standardize import Standardizer

N_BOOT = 40


def _data(trace: str) -> tuple[np.ndarray, np.ndarray]:
    table = load_table()
    Z = Standardizer(table).transform(table)
    return design(Z[(table["trace"] == trace).to_numpy()], POOL), chosen_of(table, trace)


def _bootstrap(args: tuple[str, int]) -> tuple[str, list[str]]:
    trace, seed = args
    X, chosen = _data(trace)
    s = np.random.default_rng(seed).integers(0, len(chosen), len(chosen))
    subset, _ = forward_select(X[s], chosen[s], POOL)
    return trace, [POOL[k] for k in subset]


def _thresholds(trace: str) -> dict:
    X, chosen = _data(trace)
    out = {"trace": SHORT[trace]}
    for gain in (0.005, 0.01, 0.02):
        subset, _ = forward_select(X, chosen, POOL, min_gain=gain)
        out[f"gain {gain}"] = ", ".join(POOL[k] for k in subset)
    return out


def main() -> None:
    with Pool(4) as pool:
        boots = pool.map(_bootstrap, [(t, s) for t in GPT_TRACES for s in range(N_BOOT)])
        thresholds = pool.map(_thresholds, GPT_TRACES)
    counts = pd.DataFrame(0.0, index=POOL, columns=[SHORT[t] for t in GPT_TRACES])
    for trace, terms in boots:
        counts.loc[terms, SHORT[trace]] += 1 / N_BOOT
    counts = counts.loc[counts.max(axis=1) > 0].sort_values(SHORT[GPT_TRACES[0]], ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    counts.round(2).to_csv(OUT / "term_stability_bootstrap.csv")
    print("Inclusion probability over 40 bootstrap resamples:")
    print(counts.round(2).to_string())
    print()
    save_and_print(pd.DataFrame(thresholds), "term_stability_thresholds")


if __name__ == "__main__":
    main()

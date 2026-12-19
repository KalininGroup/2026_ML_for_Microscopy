"""Compares the 15 linear terms with the full 21-term pool, both with the nested penalty."""

import pandas as pd

from src.data.feature_table import chosen_of, design, load_table
from src.data.loading import SHORT, TRACES
from src.experiments.common import save_and_print
from src.features.sets import LINEAR, POOL
from src.models.choice import cross_validate, cv_metrics, interval, log_likelihood, nested_formula
from src.models.standardize import Standardizer


def main() -> None:
    table = load_table()
    Z = Standardizer(table).transform(table)
    sets = {"15 linear": LINEAR, "21 incl. squares": POOL}
    rows = []
    for trace in TRACES:
        m = (table["trace"] == trace).to_numpy()
        chosen = chosen_of(table, trace)
        for name, cols in sets.items():
            oof = cross_validate(nested_formula(design(Z[m], cols), chosen), len(chosen))
            met = cv_metrics(oof, chosen)
            top1, low, high = interval(met["top1"])
            rows.append({"trace": SHORT[trace], "set": name, "top1": top1, "ci": f"[{low:.0%}, {high:.0%}]",
                         "top3": met["top3"].mean(), "loglik": log_likelihood(oof, chosen).mean()})
        print(rows[-2], rows[-1], flush=True)
    save_and_print(pd.DataFrame(rows), "vocabulary_vs_selection")


if __name__ == "__main__":
    main()

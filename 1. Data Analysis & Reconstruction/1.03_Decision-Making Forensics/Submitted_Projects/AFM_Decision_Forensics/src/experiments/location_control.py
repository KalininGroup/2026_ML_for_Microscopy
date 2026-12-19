"""Adds the window's position on the scan to the full model, as a control."""

import pandas as pd

from src.data.feature_table import chosen_of, design, load_table, standardized
from src.data.loading import SHORT, TRACES
from src.experiments.common import save_and_print
from src.features.sets import POOL
from src.models.choice import cross_validate, cv_metrics, interval, log_likelihood, nested_formula
from src.models.standardize import Standardizer

LOCATION = ["dist_to_scan_edge", "dist_center"]


def main() -> None:
    table = load_table()
    Z = Standardizer(table).transform(table)
    Z[LOCATION] = standardized(table, LOCATION)
    rows = []
    for trace in TRACES:
        m = (table["trace"] == trace).to_numpy()
        chosen = chosen_of(table, trace)
        res = {}
        for name, cols in {"full": POOL, "+location": POOL + LOCATION}.items():
            oof = cross_validate(nested_formula(design(Z[m], cols), chosen), len(chosen))
            res[name] = cv_metrics(oof, chosen) | {"loglik": log_likelihood(oof, chosen).mean(axis=0)}
        d1 = interval(res["+location"]["top1"] - res["full"]["top1"])
        dl = interval(res["+location"]["loglik"] - res["full"]["loglik"])
        rows.append({"trace": SHORT[trace], "top1_full": res["full"]["top1"].mean(),
                     "top1_+location": res["+location"]["top1"].mean(),
                     "d_top1": f"{d1[0]:+.3f} [{d1[1]:+.3f}, {d1[2]:+.3f}]",
                     "d_loglik": f"{dl[0]:+.3f} [{dl[1]:+.3f}, {dl[2]:+.3f}]"})
    save_and_print(pd.DataFrame(rows), "location_control")


if __name__ == "__main__":
    main()

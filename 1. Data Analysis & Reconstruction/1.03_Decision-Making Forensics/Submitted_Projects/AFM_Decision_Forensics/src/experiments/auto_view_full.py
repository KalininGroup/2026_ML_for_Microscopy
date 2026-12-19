"""Refits the full model on auto-contrasted patches and compares it with the shared-brightness-scale model."""

import pandas as pd

from src.data.feature_table import chosen_of, design, load_table
from src.data.loading import PATCH, SHORT, TRACES, agent_image
from src.experiments.common import save_and_print
from src.features.patch import describe
from src.features.sets import LINEAR, POOL
from src.models.choice import (
    cross_validate, cv_metrics, fit_weights, interval, log_likelihood, nested_formula, select_penalty)
from src.models.standardize import Standardizer


def auto_view_table(table: pd.DataFrame) -> pd.DataFrame:
    image = agent_image()
    windows = table[["row", "col"]].drop_duplicates()
    rows = []
    for r, c in windows.itertuples(index=False):
        p = image[r : r + PATCH, c : c + PATCH].astype(float)
        rows.append({"row": r, "col": c} | describe((p - p.min()) / max(p.max() - p.min(), 1e-6)))
    auto = table.drop(columns=LINEAR).merge(pd.DataFrame(rows)[["row", "col"] + LINEAR], on=["row", "col"], how="left")
    return auto.set_index(table.index)


def main() -> None:
    table = load_table()
    views = {"shared": table, "auto": auto_view_table(table)}
    designs = {v: Standardizer(t).transform(t) for v, t in views.items()}
    rows, weights = [], {}
    for trace in list(TRACES[:3]) + ["simulated_decision_trace_0", "simulated_decision_trace_2"]:
        m = (table["trace"] == trace).to_numpy()
        chosen = chosen_of(table, trace)
        res = {}
        for v, Z in designs.items():
            X = design(Z[m], POOL)
            oof = cross_validate(nested_formula(X, chosen), len(chosen))
            res[v] = cv_metrics(oof, chosen) | {"loglik": log_likelihood(oof, chosen).mean(axis=0)}
            weights[(SHORT[trace], v)] = pd.Series(fit_weights(X, chosen, select_penalty(X, chosen)), index=POOL)
        row = {"trace": SHORT[trace]}
        for key in ("top1", "loglik"):
            row[f"{key}_shared"], row[f"{key}_auto"] = res["shared"][key].mean(), res["auto"][key].mean()
            mean, low, high = interval(res["auto"][key] - res["shared"][key])
            row[f"{key}_auto_minus_shared"] = f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"
        rows.append(row)
        print(row, flush=True)
    save_and_print(pd.DataFrame(rows), "auto_view_full")
    w = pd.DataFrame(weights).round(2)
    print("\nGPT 1 weights, shared vs auto view (top 8 by |auto weight|):")
    g1 = w[[("GPT 1", "shared"), ("GPT 1", "auto")]]
    print(g1.reindex(g1[("GPT 1", "auto")].abs().sort_values(ascending=False).index).head(8).to_string())


if __name__ == "__main__":
    main()

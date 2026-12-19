"""Selects a compact formula per run by nested forward selection and reports its accuracy and weights."""

import pandas as pd

from src.data.feature_table import chosen_of, design, load_table, standardized
from src.data.loading import SHORT, TRACES
from src.experiments.common import OUT, save_and_print
from src.features.sets import POOL, SQUARED
from src.models.choice import cross_validate, cv_metrics, fit_weights, log_likelihood
from src.models.selection import forward_select, selected_formula


def main() -> None:
    table = load_table()
    for f in SQUARED:
        table[f"{f}^2"] = standardized(table, [f])[f] ** 2
    z = standardized(table, POOL)
    rows, formulas = [], []
    for trace in TRACES:
        m = table["trace"] == trace
        chosen = chosen_of(table, trace)
        X = design(z[m], POOL)
        picked: list[list[str]] = []
        oof = cross_validate(selected_formula(X, chosen, POOL, picked), len(chosen))
        metrics = cv_metrics(oof, chosen)
        stability = pd.Series([f for p in picked for f in p]).value_counts() / len(picked)

        subset, penalty = forward_select(X, chosen, POOL)
        weights = fit_weights(X[:, :, subset], chosen, penalty)
        rows.append({"trace": SHORT[trace], "top1": metrics["top1"].mean(), "top3": metrics["top3"].mean(),
                     "rank": metrics["rank"].mean(), "loglik": log_likelihood(oof, chosen).mean(),
                     "n_features": len(subset), "penalty": penalty})
        for k, w in zip(subset, weights):
            formulas.append({"trace": SHORT[trace], "feature": POOL[k], "weight": w,
                             "selected_in_folds": stability.get(POOL[k], 0.0)})
        print(f"{SHORT[trace]}: top-1 {metrics['top1'].mean():.0%} | " +
              ", ".join(f"{POOL[k]} {w:+.2f}" for k, w in sorted(zip(subset, weights), key=lambda x: -abs(x[1]))),
              flush=True)
    save_and_print(pd.DataFrame(rows), "compact_formulas_accuracy")
    pd.DataFrame(formulas).to_csv(OUT / "compact_formulas_weights.csv", index=False)


if __name__ == "__main__":
    main()

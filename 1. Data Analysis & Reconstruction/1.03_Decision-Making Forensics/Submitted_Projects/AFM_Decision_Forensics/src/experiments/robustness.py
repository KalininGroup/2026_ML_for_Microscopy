"""Runs the nested-penalty evaluation, permutation tests with the evidence rule, and the null run on random agents."""

import numpy as np
import pandas as pd

from src.data.feature_table import chosen_of, design, load_table, standardized
from src.data.loading import SHORT, TRACES
from src.experiments.common import OUT, formula_metrics, save_and_print
from src.features.sets import ROUND2
from src.models.choice import (
    cross_validate, cv_metrics, evidence_count, fit_weights, log_likelihood, nested_formula, permutation_p,
    permutation_weights, select_penalty)

MIN_EVIDENCE = 5
ALPHA = 0.05


def main() -> None:
    table = load_table()
    z = standardized(table, ROUND2)
    acc_rows, weight_rows = [], []
    for trace in TRACES:
        m = table["trace"] == trace
        chosen = chosen_of(table, trace)
        X, X_raw = design(z[m], ROUND2), design(table[m], ROUND2)

        fixed = formula_metrics(X, chosen, 1.0)
        penalties: list[float] = []
        oof = cross_validate(nested_formula(X, chosen, penalties), len(chosen))
        nested = cv_metrics(oof, chosen) | {"loglik": log_likelihood(oof, chosen).mean(axis=0)}
        acc_rows.append({"trace": SHORT[trace], "top1_fixed": fixed["top1"].mean(), "top1_nested": nested["top1"].mean(),
                         "loglik_fixed": fixed["loglik"].mean(), "loglik_nested": nested["loglik"].mean(),
                         "penalties_chosen": " ".join(f"{p:g}" for p in sorted(set(penalties)))})

        penalty = select_penalty(X, chosen)
        w = fit_weights(X, chosen, penalty)
        p = permutation_p(w, permutation_weights(X, penalty))
        evidence = evidence_count(X_raw, chosen)
        for j, f in enumerate(ROUND2):
            verdict = ("not enough evidence" if evidence[j] < MIN_EVIDENCE
                       else "prefers" if p[j] < ALPHA and w[j] > 0 else "avoids" if p[j] < ALPHA else "no effect")
            weight_rows.append({"trace": SHORT[trace], "feature": f, "penalty": penalty, "weight": w[j],
                                "p_perm": p[j], "evidence": evidence[j], "verdict": verdict})
    save_and_print(pd.DataFrame(acc_rows), "robustness_accuracy")
    weights = pd.DataFrame(weight_rows)
    weights.to_csv(OUT / "robustness_weights.csv", index=False)
    print()
    print(weights.pivot(index="feature", columns="trace", values="verdict").loc[ROUND2].to_string())

    null_rows = []
    rng = np.random.default_rng(7)
    for trace in ("gpt_decision_trace_0", "gpt_decision_trace_2"):  # the two distinct candidate pools
        X = design(z[table["trace"] == trace], ROUND2)
        for agent in range(20):
            random_pick = rng.integers(0, 20, len(X))
            oof = cross_validate(nested_formula(X, random_pick), len(X))
            null_rows.append({"pool": SHORT[trace], "agent": agent, "top1": cv_metrics(oof, random_pick)["top1"].mean()})
    null = pd.DataFrame(null_rows)
    null.to_csv(OUT / "robustness_null.csv", index=False)
    print("\nNull run (random agents through the full nested pipeline):")
    print(null.groupby("pool")["top1"].agg(["mean", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()

"""Companion to run_drift_diagnostics.py (decision D-027): exact deterministic rules. LABEL-FREE.

sim1 picks the darkest candidate in 69 of 70 DEV steps and still showed a "drift" gain.
Is that a property of any hard rule approximated by a smooth logit, or of one particular
sequence of candidate sets? Three exact rules (argmin mean, argmax mean, argmin std) are
applied to the DEV candidate sets of collection A and, independently, of collection B,
and the E-016 drift comparison is run on each. No recorded choice is read.

    python scripts/run_drift_deterministic.py [--config configs/dev_experiments.json]
"""
import argparse

import numpy as np

from dmf import experiment, features

from run_drift_diagnostics import TAU, brief, compare


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dev_experiments.json")
    ap.add_argument("--out", default="reports/drift_deterministic_rules.json")
    args = ap.parse_args()
    cfg = experiment.load_config(args.config)
    cv, grid = cfg["cv"], cfg["grids"]["independent"]

    out = {}
    for collection in ("A", "B"):
        feats = experiment.dev_content(collection)
        x = features.feature_matrix(feats, cfg["content_features"])
        rules = {"argmin mean": feats["mean"].argmin(1), "argmax mean": feats["mean"].argmax(1),
                 "argmin std": feats["std"].argmin(1)}
        for label, y in rules.items():
            r = compare((x, y, grid, cv, cfg["seed"], TAU, cfg["bootstrap_ci_draws"]))
            diff = np.array(r["per_step_difference"])
            top = np.argsort(-np.abs(diff))[:4]
            r["four_largest_steps"] = [int(t) for t in top]
            r["sum_of_four_largest"], r["sum_of_all"] = float(diff[top].sum()), float(diff.sum())
            out[f"set {collection} DEV, exact {label}"] = r
            print(f"  set {collection} DEV, exact {label:>11}: {brief(r)}   content logp {r['content_logp']:.3f}"
                  f"   4 largest steps {r['four_largest_steps']} carry {diff[top].sum():+.2f} of {diff.sum():+.2f} nats")
    experiment.save_result(args.out, {"label_free": True, "rules": out}, cfg)


if __name__ == "__main__":
    main()

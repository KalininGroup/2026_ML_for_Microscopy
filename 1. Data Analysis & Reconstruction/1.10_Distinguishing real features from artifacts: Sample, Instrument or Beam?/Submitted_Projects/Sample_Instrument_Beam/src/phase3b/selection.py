"""B3: selection-bias-aware evaluation of the complete model-selection procedure.

Comparing dozens of configurations on the same 30 cases and reporting the best one is
optimistically biased.  Here a *pre-declared* candidate shortlist is wrapped in
``SelectBestCandidate``, which picks a candidate using only inner CV on each outer
training fold.  Evaluating that wrapper with the outer protocols estimates the
performance of "select then fit", which is exactly the procedure used for the final model.

Two shortlists are evaluated:
    frozen_only   : candidates restricted to the frozen 26-feature schema
    with_supplementary : candidates may also use the Phase 3B supplementary diagnostics
"""

from __future__ import annotations

import json

import pandas as pd

from src.phase3b.estimators import Spec, build
from src.phase3b.experiments import EXPERIMENTS, flatten, evaluate
from src.phase3b.feature_sets import feature_names
from src.phase3b.models import SelectBestCandidate

def _k(cfg) -> tuple:
    return tuple(cfg["select_k"])


def shortlist(kind: str, cfg: dict) -> dict[str, Spec]:
    k = _k(cfg)
    sets = ("F26", "P2_20", "F23_contingency") if kind == "frozen_only" else ("S", "P2_20_S", "F26_S")
    cands: dict[str, Spec] = {}
    for fs in sets:
        cands[f"logistic|{fs}"] = Spec("logistic_l2", fs, "prior", "standard", k)
        cands[f"lda|{fs}"] = Spec("shrinkage_lda", fs, "prior", "standard", k)
        cands[f"rbf_svm|{fs}"] = Spec("rbf_svm", fs, "prior", "standard", k)
        cands[f"extra_trees|{fs}"] = Spec("extra_trees", fs, "prior", "standard", ("all",))
    return cands


def selection_estimator(kind: str, cfg: dict):
    cands = shortlist(kind, cfg)
    return SelectBestCandidate({name: build(spec, feature_names(spec.feature_set)) for name, spec in cands.items()},
                               inner_splits=3, inner_repeats=2)


def run_selection(cfg: dict) -> pd.DataFrame:
    repeats = cfg["validation"]["repeated_stratified_repeats"]
    rows = []
    for kind, wide in (("frozen_only", "F26"), ("with_supplementary", "F26_S")):
        # The wide matrix contains every column any candidate may use; each candidate's
        # ColumnTransformer selects its own named columns, so no candidate sees extra features.
        spec = Spec(f"select_best[{kind}]", wide, "prior", "standard", ("inner",))
        for protocol in ("repeated_stratified", "loso", "l2so"):
            record = evaluate(spec, protocol, repeats, cfg["n_jobs"], estimator=selection_estimator(kind, cfg))
            row = flatten(record)
            picks = pd.Series([f.get("selected_") for f in record["fold_info"]]).value_counts()
            row["selected_candidates"] = json.dumps(picks.to_dict())
            rows.append(row)
            print(f"[selection] {kind:20s} {protocol:20s} acc={record['agg_accuracy']:.3f} "
                  f"mF1={record['agg_macro_f1']:.1f} score={record['agg_challenge_score']:.1f} "
                  f"picks={picks.to_dict()}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(EXPERIMENTS / "selection_summary.csv", index=False)
    return table

"""B3 uncertainty analysis for the key configurations.

Usage::

    python -m src.phase3b.uncertainty [--permutations 50]

Outputs (results/phase3b/uncertainty/):
    intervals.csv              point estimates + 95% case-bootstrap CIs + Wilson CIs (accuracy, recalls)
    case_stability.csv         per-case fraction of repeats classified correctly, mean scores
    official_scorer_dev_oof.json  unmodified official scorer applied to dev OOF predictions
    permutation_test.json      label-permutation null distribution of the challenge score (same nested protocol)
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase3b.config import OFFICIAL_CHALLENGE, ORIGINS, RESULTS
from src.phase3b.data import Dataset
from src.phase3b.estimators import Spec, build
from src.phase3b.experiments import evaluate
from src.phase3b.feature_sets import load_dev_dataset
from src.phase3b.scoring import bootstrap_metrics, full_metrics, wilson_interval
from src.phase3b.validation import run_protocol, summarize

OUT = RESULTS / "uncertainty"


def key_records() -> dict[str, dict]:
    """Completed (cached) evaluations only; protocols that did not finish are reported as missing."""
    from src.phase3b.config import load_config
    from src.phase3b.experiments import load_cached
    from src.phase3b.predict import load_final_config

    k = tuple(load_config()["select_k"])
    final = load_final_config()
    ref = Spec(**{a: (tuple(b) if isinstance(b, list) else b) for a, b in final["reference_spec"].items()})
    names = {
        "phase2_features_logistic": Spec("logistic_l2", "P2_20", "none", "standard", k).name,
        "frozen_F26_logistic_prior": Spec("logistic_l2", "F26", "prior", "standard", k).name,
        "best_frozen_sweep_rbf_svm_F26_prior": Spec("rbf_svm", "F26", "prior", "standard", k).name,
        "final_selected_candidate_lda_S": ref.name,
        "selection_frozen_only": Spec("select_best[frozen_only]", "F26", "prior", "standard", ("inner",)).name,
        "selection_with_supplementary": Spec("select_best[with_supplementary]", "F26_S", "prior", "standard",
                                             ("inner",)).name,
    }
    records = {}
    for label, name in names.items():
        for protocol in ("repeated_stratified", "loso", "l2so"):
            rec = load_cached(name, protocol)
            if rec is None:
                print(f"MISSING (not completed): {label} {protocol}")
                continue
            records[f"{label}|{protocol}"] = rec
    return records


def official_dev_score(agg: pd.DataFrame) -> dict:
    """Run the unmodified official scorer CLI on dev OOF predictions (public dev labels only)."""
    with tempfile.TemporaryDirectory() as tmp:
        pred = Path(tmp) / "pred.csv"
        truth = Path(tmp) / "truth.csv"
        agg[["case", "pred"]].rename(columns={"pred": "origin"}).to_csv(pred, index=False)
        # The scorer only scores rows with split == "test"; dev cases are relabelled for this local use only.
        agg[["case", "origin", "specimen"]].assign(split="test").to_csv(truth, index=False)
        out = subprocess.run([sys.executable, str(OFFICIAL_CHALLENGE / "score_origin.py"), str(pred), str(truth)],
                             capture_output=True, text=True, check=True).stdout.strip()
    return ast.literal_eval(out)  # the official scorer prints a dict literal


def permutation_test(spec: Spec, n_perm: int, seed: int = 20261218) -> dict:
    data = load_dev_dataset(spec.feature_set)
    observed = summarize(run_protocol(build(spec, data.feature_names), data, "repeated_stratified", 5, n_jobs=7))
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        # permute labels within specimen so the specimen/class structure (and the README prior) is preserved
        y = data.y.copy()
        for s in np.unique(data.specimen):
            idx = np.where(data.specimen == s)[0]
            y[idx] = rng.permutation(y[idx])
        permuted = Dataset(data.cases, data.specimen, data.X, y, data.feature_names)
        null.append(summarize(run_protocol(build(spec, data.feature_names), permuted, "repeated_stratified", 5,
                                           n_jobs=7))["agg_challenge_score"])
    null = np.array(null)
    obs = observed["agg_challenge_score"]
    return {"spec": spec.name, "protocol": "repeated_stratified 5x5, labels permuted within specimen",
            "observed_challenge_score": obs, "n_permutations": n_perm,
            "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
            "null_95th_percentile": float(np.percentile(null, 95)),
            "p_value": float((1 + np.sum(null >= obs)) / (n_perm + 1)), "null_scores": null.round(2).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--permutations", type=int, default=50)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    records = key_records()
    rows, stab, official = [], [], {}
    for name, rec in records.items():
        agg = pd.DataFrame(rec["aggregated"])
        m = full_metrics(agg.origin, agg.pred, agg.specimen)
        boot = bootstrap_metrics(agg.origin, agg.pred, agg.specimen)
        row = {"configuration": name.split("|")[0], "protocol": name.split("|")[1],
               "accuracy": m["accuracy"], "accuracy_wilson95": wilson_interval(int(round(m["accuracy"] * 30)), 30),
               "macro_f1": m["macro_f1"], "contested_macro_f1": m["contested_macro_f1"],
               "challenge_score": m["challenge_score"], **boot}
        for o in ORIGINS:
            tp = int(m["confusion_matrix"][ORIGINS.index(o)][ORIGINS.index(o)])
            row[f"recall_{o}"] = m[f"recall_{o}"]
            row[f"recall_{o}_wilson95"] = wilson_interval(tp, 10)
            row[f"precision_{o}"] = m[f"precision_{o}"]
            row[f"f1_{o}"] = m[f"f1_{o}"]
        row["confusion_matrix"] = m["confusion_matrix"]
        for key in ("rep_mean_challenge_score", "rep_sd_challenge_score", "rep_min_challenge_score",
                    "rep_max_challenge_score", "rep_mean_accuracy", "rep_sd_accuracy"):
            row[key] = rec.get(key)
        rows.append(row)
        official[name] = official_dev_score(agg)
        stab.append(agg.assign(configuration=name.split("|")[0], protocol=name.split("|")[1]))
    table = pd.DataFrame(rows)
    for col in table.columns:
        if table[col].map(lambda v: isinstance(v, (list, tuple))).any():
            table[col] = table[col].map(json.dumps)
    table.to_csv(OUT / "intervals.csv", index=False)
    pd.concat(stab, ignore_index=True).to_csv(OUT / "case_stability.csv", index=False)
    (OUT / "official_scorer_dev_oof.json").write_text(json.dumps(official, indent=2), encoding="utf-8")
    if args.permutations:
        from src.phase3b.predict import load_final_config

        final = load_final_config()
        ref = Spec(**{a: (tuple(b) if isinstance(b, list) else b) for a, b in final["reference_spec"].items()})
        result = permutation_test(ref, args.permutations)
        (OUT / "permutation_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "null_scores"}, indent=2))
    print(table[["configuration", "protocol", "accuracy", "macro_f1", "challenge_score", "challenge_score_ci95",
                 "recall_sample", "recall_instrument", "recall_beam"]].to_string())


if __name__ == "__main__":
    main()

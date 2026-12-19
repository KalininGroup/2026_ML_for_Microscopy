"""B1: reproduce and audit existing results; case-level error analysis.

Usage::

    python -m src.phase3b.b1_audit [--phase2-repro-dir /path/to/scratch/worktree]

``--phase2-repro-dir`` points at a scratch checkout in which
``python -m src.phase2.features`` and ``python -m src.phase2.modeling`` were re-run;
its regenerated tables are compared with the committed ones.  Committed artifacts
are only read, never written.

Outputs (results/phase3b/b1/):
    reproduction_summary.json         numeric reproduction checks
    phase2_metric_reproduction.csv    committed vs reproduced Phase 2 metrics
    reference_oof_cases.csv           case-level OOF predictions of reference models
    error_feature_contributions.csv   per-feature logistic contributions for misclassified cases
    instrument_case_audit.csv         instrument cases: predictions and physical diagnostics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase3b.config import FEATURES_DIR, ORIGINS, PHASE2_FEATURES_CSV, PHASE3A_DEV_EXCHANGE_CSV, RESULTS, ROOT
from src.phase3b.data import load_schema
from src.phase3b.estimators import Spec, build
from src.phase3b.feature_sets import load_dev_dataset
from src.phase3b.models import aligned_proba
from src.phase3b.scoring import full_metrics
from src.phase3b.validation import run_protocol, summarize

OUT = RESULTS / "b1"

REFERENCE_SPECS = {
    "phase2_logistic_P2_20": Spec("logistic_l2", "P2_20", "none", "standard", ("all",)),
    "frozen_logistic_F26": Spec("logistic_l2", "F26", "none", "standard", ("all",)),
    "frozen_logistic_F26_prior": Spec("logistic_l2", "F26", "prior", "standard", ("all",)),
    "contingency_primary_F23": Spec("logistic_l2", "F23_contingency", "none", "standard", ("all",)),
    "supplementary_logistic_S": Spec("logistic_l2", "S", "none", "standard", ("all",)),
}


def compare_tables(committed: Path, reproduced: Path, key: str, columns: list[str]) -> dict:
    a = pd.read_csv(committed).set_index(key)
    b = pd.read_csv(reproduced).set_index(key)
    a, b = a.loc[sorted(a.index)], b.loc[sorted(a.index)]
    diff = (a[columns] - b[columns]).abs()
    rel = diff / (a[columns].abs() + 1e-9)
    per_case = rel.max(axis=1)
    return {
        "n_rows": int(len(a)),
        "max_abs_diff": float(diff.max().max()),
        "max_rel_diff": float(rel.max().max()),
        "rows_rel_diff_gt_1e-4": per_case[per_case > 1e-4].round(6).to_dict(),
    }


def phase2_metric_reproduction(repro_dir: Path) -> pd.DataFrame:
    committed = pd.read_csv(ROOT / "results" / "phase2" / "model_performance.csv")
    reproduced = pd.read_csv(repro_dir / "results" / "phase2" / "model_performance.csv")
    merged = committed.merge(reproduced, on=["model", "protocol"], suffixes=("_committed", "_reproduced"))
    for metric in ("accuracy_percent", "macro_f1_percent", "contested_macro_f1_percent", "challenge_style_score"):
        merged[f"{metric}_abs_diff"] = (merged[f"{metric}_committed"] - merged[f"{metric}_reproduced"]).abs()
    return merged


def feature_contributions(spec: Spec, data) -> pd.DataFrame:
    """Leave-one-out logistic contributions (coef x standardised value) for each case's own prediction."""
    X = data.X.copy()
    X["specimen"] = data.specimen
    rows = []
    for i in range(len(data.y)):
        train = np.arange(len(data.y)) != i
        est = build(spec, data.feature_names).fit(X.iloc[train], data.y[train])
        inner = est
        while not hasattr(inner, "best_estimator_"):
            inner = getattr(inner, "base_", None) or getattr(inner, "base", None)
        pipe = inner.best_estimator_
        z = pipe[:-1].transform(X.iloc[[i]])
        names = pipe[:-1].get_feature_names_out()
        coef = pipe[-1].coef_
        classes = list(pipe[-1].classes_)
        pred = ORIGINS[int(np.argmax(aligned_proba(est, X.iloc[[i]])[0]))]
        true = data.y[i]
        if pred == true:
            continue
        # contribution of each feature to (pred-class score - true-class score)
        delta = coef[classes.index(pred)] - coef[classes.index(true)]
        contrib = z[0] * delta
        order = np.argsort(-contrib)
        for rank, j in enumerate(order[:5]):
            rows.append({"case": data.cases[i], "specimen": data.specimen[i], "true": true, "loo_pred": pred,
                         "rank": rank + 1, "feature": names[j], "standardised_value": float(z[0, j]),
                         "contribution_toward_error": float(contrib[j])})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-repro-dir", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    schema = load_schema()
    summary: dict = {}

    # 1. Frozen Phase 3A dev extraction reproduced with the unchanged extractor
    repro_dev = FEATURES_DIR / "dev_features_frozen26.csv"
    if repro_dev.exists():
        summary["phase3a_dev_feature_reproduction"] = compare_tables(
            PHASE3A_DEV_EXCHANGE_CSV, repro_dev, "case", schema["numeric"])

    # 2. Phase 2 features and models re-run in a scratch checkout
    if args.phase2_repro_dir:
        summary["phase2_feature_reproduction_all_90"] = compare_tables(
            PHASE2_FEATURES_CSV, args.phase2_repro_dir / "results" / "phase2" / "features_v2_all_cases.csv",
            "case", schema["phase2"])
        metrics = phase2_metric_reproduction(args.phase2_repro_dir)
        metrics.to_csv(OUT / "phase2_metric_reproduction.csv", index=False)
        summary["phase2_metric_reproduction_max_abs_diff"] = float(
            metrics.filter(like="_abs_diff").max().max())

    # 3. Reference models under the Phase 3B protocols; case-level OOF tables
    case_rows, metric_rows = [], []
    for label, spec in REFERENCE_SPECS.items():
        data = load_dev_dataset(spec.feature_set)
        for protocol in ("repeated_stratified", "loso"):
            result = run_protocol(build(spec, data.feature_names), data, protocol, args.repeats, n_jobs=4)
            s = summarize(result)
            metric_rows.append({"reference": label, "protocol": protocol,
                                **{k: s[k] for k in s if k.startswith("agg_") or k.startswith("rep_mean")}})
            agg = result.aggregated.assign(reference=label, protocol=protocol)
            case_rows.append(agg)
    cases = pd.concat(case_rows, ignore_index=True)
    cases.to_csv(OUT / "reference_oof_cases.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(OUT / "reference_metrics.csv", index=False)

    # 4. Which features push misclassified cases toward the wrong class (frozen F26 reference)
    data = load_dev_dataset("F26")
    feature_contributions(REFERENCE_SPECS["frozen_logistic_F26"], data).to_csv(
        OUT / "error_feature_contributions.csv", index=False)

    # 5. Instrument-to-sample audit: frozen reference vs. supplementary diagnostics
    supp = pd.read_csv(FEATURES_DIR / "dev_features_supplementary.csv")
    frozen = cases[(cases.reference == "frozen_logistic_F26") & (cases.protocol == "repeated_stratified")]
    supp_pred = cases[(cases.reference == "supplementary_logistic_S") & (cases.protocol == "repeated_stratified")]
    audit = frozen[frozen.origin == "instrument"][["case", "specimen", "pred", "p_sample", "p_instrument", "p_beam"]]
    audit = audit.rename(columns={"pred": "F26_pred", "p_sample": "F26_p_sample",
                                  "p_instrument": "F26_p_instrument", "p_beam": "F26_p_beam"})
    audit = audit.merge(supp_pred[["case", "pred", "p_instrument"]].rename(
        columns={"pred": "S_pred", "p_instrument": "S_p_instrument"}), on="case")
    audit = audit.merge(supp[["case", "adjacent_step_ratio_log", "step_model_gain", "step_onset_frame",
                              "drift_velocity_sigma", "detector_fixed_pixel_z", "detector_fixed_column_z"]],
                        on="case")
    audit.to_csv(OUT / "instrument_case_audit.csv", index=False)
    summary["frozen_F26_instrument_to_sample"] = int((audit.F26_pred == "sample").sum())
    summary["supplementary_S_instrument_to_sample"] = int((audit.S_pred == "sample").sum())
    (OUT / "reproduction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

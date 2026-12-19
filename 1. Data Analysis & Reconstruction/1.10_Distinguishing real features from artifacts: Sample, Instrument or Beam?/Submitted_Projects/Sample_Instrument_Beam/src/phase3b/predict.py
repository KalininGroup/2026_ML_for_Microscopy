"""Fit the frozen final configuration on all 30 development cases and predict the 60 test cases.

Usage::

    python -m src.phase3b.predict                   # uses configs/final_model.yaml
    python -m src.phase3b.predict --validate-only   # re-validate submission/predictions.csv

Outputs:
    submission/predictions.csv                         official format: case,origin
    results/phase3b/final/test_predictions_detailed.csv  scores, margins, uncertainty flags, onset diagnostics
    results/phase3b/final/final_model_manifest.json      configuration, selection and checksums

The test split is loaded through ``load_test``, which never touches any label source.
No test-set information is used for fitting, selection or thresholds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.phase3b.config import CASES_CSV, CONFIG_DIR, FEATURES_DIR, ORIGINS, RESULTS, ROOT, SUBMISSION_DIR, load_config
from src.phase3b.estimators import Spec, build
from src.phase3b.feature_sets import feature_names, load_dev_dataset, load_test_dataset
from src.phase3b.models import aligned_proba

FINAL = RESULTS / "final"


class SubmissionError(ValueError):
    pass


def validate_submission(path: Path) -> dict:
    """Structural validation against the official challenge requirements."""
    text = Path(path).read_text(encoding="utf-8")
    rows = list(csv.reader(text.splitlines()))
    if not rows or rows[0] != ["case", "origin"]:
        raise SubmissionError(f"Header must be exactly 'case,origin', got {rows[:1]}")
    body = rows[1:]
    if any(len(r) != 2 for r in body):
        raise SubmissionError("Every row must have exactly two fields")
    cases = [r[0] for r in body]
    labels = [r[1] for r in body]
    official = pd.read_csv(CASES_CSV)
    expected = sorted(official.loc[official.split == "test", "case"])
    if len(cases) != len(set(cases)):
        raise SubmissionError("Duplicate case identifiers")
    if sorted(cases) != expected:
        missing = sorted(set(expected) - set(cases))
        extra = sorted(set(cases) - set(expected))
        raise SubmissionError(f"Case set mismatch: missing={missing} extra={extra}")
    bad = sorted({l for l in labels if l not in ORIGINS})
    if bad:
        raise SubmissionError(f"Invalid origin values: {bad}")
    # The official scorer reads it with csv.DictReader; confirm it parses identically.
    with Path(path).open() as handle:
        parsed = {r["case"]: r["origin"] for r in csv.DictReader(handle)}
    if len(parsed) != 60:
        raise SubmissionError("Official-style parse did not yield 60 predictions")
    return {"rows": len(body), "unique_cases": len(set(cases)), "matches_official_test_split": True,
            "label_counts": pd.Series(labels).value_counts().to_dict()}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_final_config(path: Path | None = None) -> dict:
    path = path or CONFIG_DIR / "final_model.yaml"
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def final_estimator(cfg: dict):
    """Return (estimator, wide feature-set name, description)."""
    if cfg["type"] == "spec":
        spec = Spec(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg["spec"].items()})
        return build(spec, feature_names(spec.feature_set)), spec.feature_set, spec.name
    if cfg["type"] == "selection":
        from src.phase3b.selection import selection_estimator

        kind = cfg["shortlist"]
        return selection_estimator(kind, load_config()), cfg["wide_feature_set"], f"select_best[{kind}]"
    raise ValueError(cfg["type"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--uncertainty-margin", type=float, default=0.15)
    parser.add_argument("--alternative", choices=["frozen_only"], default=None,
                        help="export an alternative (non-submission) prediction set to results/phase3b/final/")
    args = parser.parse_args()
    out_csv = SUBMISSION_DIR / "predictions.csv"
    if args.alternative:
        cfg = {"type": "selection", "shortlist": args.alternative, "wide_feature_set": "F26"}
        estimator, wide, _ = final_estimator(cfg)
        dev, test = load_dev_dataset(wide), load_test_dataset(wide)
        Xd = dev.X.copy(); Xd["specimen"] = dev.specimen
        Xt = test.X.copy(); Xt["specimen"] = test.specimen
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = estimator.fit(Xd, dev.y)
            proba = aligned_proba(fitted, Xt)
        FINAL.mkdir(parents=True, exist_ok=True)
        alt = FINAL / f"predictions_{args.alternative}.csv"
        pd.DataFrame({"case": test.cases, "origin": np.array(ORIGINS)[np.argmax(proba, axis=1)]}).sort_values(
            "case").to_csv(alt, index=False, lineterminator="\n")
        report = validate_submission(alt)
        print(json.dumps({"alternative": args.alternative, "selected_candidate": fitted.selected_,
                          "validation": report}, indent=2))
        return
    if args.validate_only:
        print(json.dumps(validate_submission(out_csv), indent=2))
        return

    cfg = load_final_config(args.config)
    estimator, wide, description = final_estimator(cfg)
    dev = load_dev_dataset(wide)
    test = load_test_dataset(wide)
    if list(dev.X.columns) != list(test.X.columns):
        raise RuntimeError("Development and test feature columns are not aligned")
    Xd = dev.X.copy(); Xd["specimen"] = dev.specimen
    Xt = test.X.copy(); Xt["specimen"] = test.specimen
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = estimator.fit(Xd, dev.y)
        proba = aligned_proba(fitted, Xt)
    pred = np.array(ORIGINS)[np.argmax(proba, axis=1)]
    ordered = np.sort(proba, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    FINAL.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame({"case": test.cases, "origin": pred}).sort_values("case")
    submission.to_csv(out_csv, index=False, lineterminator="\n")
    validation = validate_submission(out_csv)

    supp = pd.read_csv(FEATURES_DIR / "test_features_supplementary.csv").set_index("case")
    detailed = pd.DataFrame({
        "case": test.cases, "specimen": test.specimen, "origin": pred,
        **{f"score_{o}": proba[:, i] for i, o in enumerate(ORIGINS)},
        "top2_margin": margin,
        "low_confidence": margin < args.uncertainty_margin,
        # Bonus diagnostics (not used for the class decision): most likely onset frame of a step change
        "diagnostic_step_onset_frame": supp.loc[test.cases, "step_onset_frame"].to_numpy(),
        "diagnostic_detector_fixed_pixel_z": supp.loc[test.cases, "detector_fixed_pixel_z"].to_numpy(),
    }).sort_values("case")
    detailed.to_csv(FINAL / "test_predictions_detailed.csv", index=False)

    selected = getattr(fitted, "selected_", None)
    manifest = {
        "final_configuration": cfg,
        "description": description,
        "selected_candidate": selected,
        "inner_selection_scores": getattr(fitted, "inner_scores_", None),
        "trained_on": {"n_cases": int(len(dev.y)), "class_counts": pd.Series(dev.y).value_counts().to_dict()},
        "feature_columns": list(dev.X.columns),
        "input_checksums": {
            str(p.relative_to(ROOT)): sha256(p) for p in [
                FEATURES_DIR / "test_features_frozen26.csv",
                FEATURES_DIR / "test_features_supplementary.csv",
                FEATURES_DIR / "dev_features_supplementary.csv",
                ROOT / "results" / "phase3a2" / "development_features_phase3a2.csv",
            ]
        },
        "submission_sha256": sha256(out_csv),
        "submission_validation": validation,
        "n_low_confidence": int(detailed.low_confidence.sum()),
        "test_labels_accessed": False,
        "test_feedback_used_for_selection": False,
    }
    (FINAL / "final_model_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("description", "selected_candidate", "submission_validation",
                                                "n_low_confidence")}, indent=2, default=str))


if __name__ == "__main__":
    main()

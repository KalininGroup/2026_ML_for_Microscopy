"""Integrity and scope checks for the completed Phase 3A.2 deliverables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase2.features import MODEL_FEATURES


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3a2"
FORMATS = ("png", "svg", "pdf")
FIGURES = (
    "synthetic_perturbation_response",
    "synthetic_validation_performance",
    "development_feature_distributions",
    "instrument_case_trajectories",
    "feature_correlation_with_phase2",
    "feature_comparison_by_specimen",
)


def main() -> None:
    exchange = pd.read_csv(RESULTS / "development_features_phase3a2.csv")
    decisions = pd.read_csv(RESULTS / "feature_decisions.csv")
    synthetic = pd.read_csv(RESULTS / "synthetic_validation_cases.csv")
    manifest = json.loads((RESULTS / "development_feature_manifest.json").read_text(encoding="utf-8"))
    synthetic_manifest = json.loads((RESULTS / "synthetic_manifest.json").read_text(encoding="utf-8"))
    retained = decisions.loc[decisions.recommendation.eq("retain"), "feature"].tolist()
    rejected = decisions.loc[decisions.recommendation.eq("reject"), "feature"].tolist()

    assert len(exchange) == 30 and exchange.case.nunique() == 30
    assert exchange.case.str.match(r"case-\d{3}").all()
    assert set(MODEL_FEATURES).issubset(exchange.columns)
    assert set(retained).issubset(exchange.columns)
    assert set(rejected).isdisjoint(exchange.columns)
    assert not {"origin", "label", "prediction", "oof_prediction"}.intersection(exchange.columns)
    assert exchange.phase3a_valid.astype(bool).all()
    assert np.isfinite(exchange[MODEL_FEATURES + retained].to_numpy(dtype=float)).all()
    assert manifest["n_phase2_features"] == 20 and manifest["n_phase3a_features"] == 6
    assert manifest["contains_predictions"] is False and manifest["contains_labels"] is False
    assert manifest["hidden_test_labels_accessed"] is False
    assert synthetic_manifest["n_sequences"] == len(synthetic) == 1280
    assert set(synthetic.split) == {"calibration", "validation"}
    assert set(synthetic.loc[synthetic.split.eq("calibration"), "seed"]).isdisjoint(
        set(synthetic.loc[synthetic.split.eq("validation"), "seed"])
    )
    assert synthetic_manifest["classifier_trained"] is False
    assert synthetic_manifest["test_labels_accessed"] is False
    assert synthetic_manifest["temview"]["commit"] == "54f8bba11a448ea0872020695580ede2923d27b8"
    assert (RESULTS / "PHASE3A2_FEATURE_DEVELOPMENT_REPORT.md").stat().st_size > 5000
    assert (RESULTS / "phase3a2_feature_dictionary.csv").exists()
    assert (RESULTS / "feature_correlation_spearman.csv").exists()
    for figure in FIGURES:
        for extension in FORMATS:
            path = RESULTS / "figures" / f"{figure}.{extension}"
            assert path.exists() and path.stat().st_size > 1000, path
    print("Phase 3A.2 verification passed: 30 label-free development rows, 20+6 features, 1,280 synthetic sequences, 18 figure files.")


if __name__ == "__main__":
    main()

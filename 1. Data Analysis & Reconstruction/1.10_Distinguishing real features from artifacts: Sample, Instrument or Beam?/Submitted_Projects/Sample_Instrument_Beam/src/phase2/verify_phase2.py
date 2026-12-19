"""Verify Phase 2 integrity, leakage safeguards, and reproducible deliverables."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

from .features import MODEL_FEATURES


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase2"
FIGURES = ROOT / "figures" / "phase2"
OFFICIAL = ROOT / "official"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    features_path = RESULTS / "features_v2_all_cases.csv"
    oof_path = RESULTS / "oof_predictions.csv"
    performance_path = RESULTS / "model_performance.csv"
    features = pd.read_csv(features_path, keep_default_na=False)
    oof = pd.read_csv(oof_path)
    performance = pd.read_csv(performance_path)

    assert len(MODEL_FEATURES) == 20
    assert set(MODEL_FEATURES).issubset(features.columns)
    assert len(features) == 90 and features["case"].nunique() == 90
    assert (features["split"] == "dev").sum() == 30
    assert (features["split"] == "test").sum() == 60
    assert (features.loc[features["split"] == "test", "origin"] == "").all()
    dev_cases = set(features.loc[features["split"] == "dev", "case"])
    assert set(oof["case"]).issubset(dev_cases)
    assert set(oof["protocol"]) == {"repeated_stratified", "leave_one_specimen_out"}
    assert set(performance["protocol"]) == {
        "fitted_development",
        "repeated_stratified",
        "leave_one_specimen_out",
    }

    publication_stems = {
        "representative_sequences",
        "temporal_structural_fourier_changes",
        "feature_distributions_by_class",
        "baseline_vs_improved_confusion",
        "model_performance_comparison",
        "feature_family_importance",
        "uncertainty_coverage",
    }
    for stem in publication_stems:
        for extension in ("png", "svg", "pdf"):
            assert (FIGURES / "publication" / f"{stem}.{extension}").is_file()

    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=OFFICIAL,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert status == "", f"Official checkout has tracked or untracked changes: {status}"
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=OFFICIAL, check=True, capture_output=True, text=True
    ).stdout.strip()

    manifest = {
        "phase": 2,
        "official_commit": commit,
        "official_checkout_clean": True,
        "n_cases": 90,
        "n_development_cases": 30,
        "n_unlabeled_test_cases": 60,
        "n_model_features": len(MODEL_FEATURES),
        "test_labels_present": False,
        "test_predictions_generated": False,
        "oof_predictions_development_only": True,
        "publication_figure_sets": len(publication_stems),
        "publication_formats": ["png", "svg", "pdf"],
        "sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (features_path, oof_path, performance_path)
        },
    }
    (RESULTS / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

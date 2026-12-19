"""Freeze the 26-feature interface and verify exchange/reproducibility integrity."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from src.phase2.features import MODEL_FEATURES
from src.phase3a2.physics_features import extract_phase3a_features


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3a3"
PHASE3_FEATURES = [
    "ctf_radial_step_score",
    "fourier_quadrupole_step",
    "unlogged_drift_velocity_evidence",
    "step_vs_dose_trajectory_evidence",
    "detector_coordinate_log_likelihood_ratio",
    "robust_global_gain_step",
]
PINNED_TEMVIEW = "54f8bba11a448ea0872020695580ede2923d27b8"
PINNED_OFFICIAL = "8cc3755640e0c2b881a4c56113390a2a989ed2cc"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def command(*args: str, cwd: Path | None = None) -> str:
    return subprocess.check_output(args, cwd=cwd or ROOT, text=True, encoding="utf-8", errors="replace").strip()


def file_checksums() -> dict[str, str]:
    relative = [
        "src/phase2/registration.py",
        "src/phase3a2/physics_features.py",
        "src/phase3a2/extract_development.py",
        "results/phase3a2/development_features_phase3a2.csv",
        "results/phase3a2/phase3a2_feature_dictionary.csv",
        "results/phase3a2/feature_decisions.csv",
        "results/phase3a2/synthetic_validation_cases.csv",
        "results/phase3a2/synthetic_validation_summary.csv",
    ]
    return {name: sha256(ROOT / name) for name in relative}


def verify_exchange() -> dict:
    exchange = pd.read_csv(ROOT / "results" / "phase3a2" / "development_features_phase3a2.csv")
    phase2 = pd.read_csv(ROOT / "results" / "phase2" / "features_v2_all_cases.csv")
    cases = list(csv.DictReader(
        (ROOT / "official" / "challenges" / "05-sample-instrument-beam" / "data" / "cases.csv").open(encoding="utf-8")
    ))
    official_ids = sorted(row["case"] for row in cases if row["split"] == "dev")
    exchange_ids = sorted(exchange.case.tolist())
    phase2_dev = phase2.set_index("case").loc[exchange.case]
    differences = {}
    for feature in MODEL_FEATURES:
        differences[feature] = float(
            np.max(np.abs(exchange[feature].to_numpy(float) - phase2_dev[feature].to_numpy(float)))
        )
    forbidden = sorted({"origin", "label", "prediction", "oof_prediction"}.intersection(exchange.columns))
    numeric_columns = MODEL_FEATURES + PHASE3_FEATURES
    finite = np.isfinite(exchange[numeric_columns].to_numpy(float))
    result = {
        "row_count": len(exchange),
        "unique_case_count": int(exchange.case.nunique()),
        "official_development_case_ids_match_exactly": exchange_ids == official_ids,
        "phase2_feature_count": len(MODEL_FEATURES),
        "phase3a_feature_count": len(PHASE3_FEATURES),
        "numeric_feature_count": len(numeric_columns),
        "max_absolute_phase2_serialization_difference": max(differences.values()),
        "phase2_per_feature_max_absolute_difference": differences,
        "all_numeric_values_finite": bool(finite.all()),
        "explicit_missing_rows": int((~exchange.phase3a_valid.astype(bool)).sum()),
        "forbidden_label_or_prediction_columns": forbidden,
        "dataset_level_scaling": False,
        "dataset_level_imputation": False,
        "metadata_columns": ["case", "specimen"],
        "status_columns": ["phase3a_valid", "phase3a_missing_reason"],
        "checks_pass": bool(
            len(exchange) == 30
            and exchange.case.nunique() == 30
            and exchange_ids == official_ids
            and max(differences.values()) <= 1e-12
            and finite.all()
            and not forbidden
        ),
    }
    return result


def single_case_interface_test() -> dict:
    data = ROOT / "official" / "challenges" / "05-sample-instrument-beam" / "data"
    cases = list(csv.DictReader((data / "cases.csv").open(encoding="utf-8")))
    case = next(row for row in cases if row["split"] == "dev")
    loaded = np.load(data / case["file"])
    values, traces = extract_phase3a_features(
        loaded["frames"].astype(float),
        loaded["stage_nm"].astype(float),
        float(case["pixel_A"]),
        float(case["frame_interval_s"]),
        float(case["dose_e_per_A2_per_s"]),
    )
    selected = {name: float(values[name]) for name in PHASE3_FEATURES}
    return {
        "case": case["case"],
        "input_sources": ["cases.csv metadata", case["file"]],
        "development_label_file_read": False,
        "returned_feature_names": list(selected),
        "all_retained_features_finite": bool(np.isfinite(list(selected.values())).all()),
        "trace_rows": len(traces),
        "passed": bool(len(traces) == 5 and np.isfinite(list(selected.values())).all()),
    }


def frozen_schema(checksums: dict[str, str]) -> dict:
    dictionary = pd.read_csv(ROOT / "results" / "phase3a2" / "phase3a2_feature_dictionary.csv").set_index("feature")
    new_details = []
    for feature in PHASE3_FEATURES:
        row = dictionary.loc[feature]
        new_details.append(
            {
                "name": feature,
                "dtype": "float64",
                "units": row["units"],
                "parameters": row["parameters"],
                "interpretation_limit": row["limitations"],
            }
        )
    return {
        "schema_name": "tem-view-phase3a-physics-26",
        "schema_version": "1.0.0",
        "frozen_from_phase3a2_commit": "aa957160a64ba8a738f13fa4c4014a2f760eef23",
        "join_key": {"name": "case", "dtype": "string", "unique": True},
        "metadata_columns_not_numeric_features": ["specimen"],
        "status_columns_not_numeric_features": ["phase3a_valid", "phase3a_missing_reason"],
        "original_phase2_numeric_features": [{"name": name, "dtype": "float64"} for name in MODEL_FEATURES],
        "retained_phase3a_numeric_features": new_details,
        "numeric_feature_order": MODEL_FEATURES + PHASE3_FEATURES,
        "numeric_feature_count": 26,
        "diagnostic_tables_not_for_direct_model_input": [
            "development_feature_diagnostics.csv", "development_temporal_traces.csv"
        ],
        "compatibility_note": "The detector-coordinate historical name is retained, but its value is a continuous evidence score, not a calibrated likelihood ratio or probability.",
        "frozen_file_sha256": checksums,
        "scaling_imputation_selection_contract": "Perform only inside each modeling training fold; none is embedded in the exchange table.",
    }


def reproducibility_manifest(checksums: dict[str, str]) -> dict:
    temview = ROOT / "_external" / "TEM-view"
    official = ROOT / "official"
    patches = sorted((official / "kit" / "temview_kit" / "patches").glob("*.patch"))
    package_names = ["numpy", "pandas", "scipy", "scikit-learn", "scikit-image", "matplotlib"]
    freeze = command(str(ROOT / ".venv" / "Scripts" / "python.exe"), "-m", "pip", "freeze").splitlines()
    relevant = {line.split("==", 1)[0].lower(): line for line in freeze if "==" in line}
    temview_revision = command("git", "rev-parse", "HEAD", cwd=temview)
    official_revision = command("git", "rev-parse", "HEAD", cwd=official)
    official_status = command("git", "status", "--short", cwd=official).splitlines()
    diff_text = command("git", "diff", "--binary", cwd=temview)
    manifest = {
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "node_version": command("node", "--version"),
        "packages": {name: relevant.get(name, "not reported") for name in package_names},
        "official_challenge_revision": official_revision,
        "official_challenge_expected_revision": PINNED_OFFICIAL,
        "official_revision_matches": official_revision == PINNED_OFFICIAL,
        "official_worktree_status": official_status,
        "official_worktree_clean": not official_status,
        "temview_revision": temview_revision,
        "temview_expected_revision": PINNED_TEMVIEW,
        "temview_revision_matches": temview_revision == PINNED_TEMVIEW,
        "compatibility_patches": [
            {"name": patch.name, "sha256": sha256(patch)} for patch in patches
        ],
        "temview_modified_files_after_patch": command("git", "diff", "--name-only", cwd=temview).splitlines(),
        "temview_applied_diff_sha256": hashlib.sha256(diff_text.encode("utf-8")).hexdigest(),
        "optical_split_dependence": "Phase 3A.2 calibration and validation use disjoint noise seeds but share underlying TEM-view optical image acquisitions; this is not independent specimen-level optical validation.",
        "frozen_file_sha256": checksums,
        "hidden_test_labels_accessed": False,
        "classifier_trained": False,
    }
    return manifest


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    checksums = file_checksums()
    integrity = verify_exchange()
    single_case = single_case_interface_test()
    schema = frozen_schema(checksums)
    reproducibility = reproducibility_manifest(checksums)
    (RESULTS / "feature_exchange_integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    (RESULTS / "single_case_interface_test.json").write_text(json.dumps(single_case, indent=2), encoding="utf-8")
    (RESULTS / "frozen_feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    (RESULTS / "reproducibility_manifest.json").write_text(json.dumps(reproducibility, indent=2), encoding="utf-8")
    if not integrity["checks_pass"] or not single_case["passed"]:
        raise SystemExit("Feature freeze verification failed")
    if not reproducibility["official_revision_matches"] or not reproducibility["temview_revision_matches"]:
        raise SystemExit("Pinned revision verification failed")
    print("Phase 3A.3 feature exchange and reproducibility checks passed.")


if __name__ == "__main__":
    main()

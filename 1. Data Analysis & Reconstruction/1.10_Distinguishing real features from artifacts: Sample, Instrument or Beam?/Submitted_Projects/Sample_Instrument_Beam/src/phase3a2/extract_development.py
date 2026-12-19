"""Apply the label-free Phase 3A extractor to all 30 development cases.

The integration table contains no predictions and no labels.  A separate
development-only diagnostics table carries public development labels solely for
physical validation and plotting.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase2.features import MODEL_FEATURES
from src.phase3a2.physics_features import PHASE3A_FEATURES, extract_phase3a_features


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "official" / "challenges" / "05-sample-instrument-beam" / "data"
PHASE2 = ROOT / "results" / "phase2"
RESULTS = ROOT / "results" / "phase3a2"


def accepted_features() -> list[str]:
    decisions = RESULTS / "feature_decisions.csv"
    if not decisions.exists():
        return list(PHASE3A_FEATURES)
    table = pd.read_csv(decisions)
    return table.loc[table.recommendation == "retain", "feature"].tolist()


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    cases = list(csv.DictReader((DATA / "cases.csv").open(encoding="utf-8")))
    cases = [case for case in cases if case["split"] == "dev"]
    labels = {
        row["case"]: row["origin"]
        for row in csv.DictReader((DATA / "dev_labels.csv").open(encoding="utf-8"))
    }
    phase2 = pd.read_csv(PHASE2 / "features_v2_all_cases.csv").set_index("case")
    selected = accepted_features()
    exchange_rows: list[dict] = []
    diagnostic_rows: list[dict] = []
    trace_rows: list[dict] = []
    for index, case in enumerate(cases, start=1):
        loaded = np.load(DATA / case["file"])
        try:
            values, traces = extract_phase3a_features(
                loaded["frames"].astype(float),
                loaded["stage_nm"].astype(float),
                float(case["pixel_A"]),
                float(case["frame_interval_s"]),
                float(case["dose_e_per_A2_per_s"]),
            )
            valid = all(np.isfinite(float(values[name])) for name in selected)
            reason = "" if valid else "non-finite accepted measurement"
        except Exception as exc:  # explicit missingness for teammate integration
            values = {name: np.nan for name in selected}
            traces = []
            valid = False
            reason = f"{type(exc).__name__}: {exc}"
        base = phase2.loc[case["case"]]
        exchange_rows.append(
            {
                "case": case["case"],
                "specimen": case["specimen"],
                **{name: base[name] for name in MODEL_FEATURES},
                **{name: values.get(name, np.nan) for name in selected},
                "phase3a_valid": bool(valid),
                "phase3a_missing_reason": reason,
            }
        )
        diagnostic_rows.append(
            {
                "case": case["case"],
                "origin": labels[case["case"]],
                "specimen": case["specimen"],
                **values,
                "phase3a_valid": bool(valid),
                "phase3a_missing_reason": reason,
            }
        )
        for row in traces:
            trace_rows.append(
                {
                    "case": case["case"],
                    "origin": labels[case["case"]],
                    "specimen": case["specimen"],
                    **row,
                }
            )
        print(f"[{index:02d}/{len(cases)}] {case['case']} {'ok' if valid else reason}", flush=True)

    exchange = pd.DataFrame(exchange_rows).sort_values("case")
    diagnostics = pd.DataFrame(diagnostic_rows).sort_values("case")
    traces = pd.DataFrame(trace_rows).sort_values(["case", "frame"])
    exchange.to_csv(RESULTS / "development_features_phase3a2.csv", index=False)
    diagnostics.to_csv(RESULTS / "development_feature_diagnostics.csv", index=False)
    traces.to_csv(RESULTS / "development_temporal_traces.csv", index=False)
    (RESULTS / "development_feature_manifest.json").write_text(
        json.dumps(
            {
                "n_cases": len(exchange),
                "split": "development only",
                "phase2_features_preserved": MODEL_FEATURES,
                "phase3a_features_appended": selected,
                "n_phase2_features": len(MODEL_FEATURES),
                "n_phase3a_features": len(selected),
                "contains_predictions": False,
                "contains_labels": False,
                "diagnostics_table_contains_public_dev_labels": True,
                "hidden_test_labels_accessed": False,
                "dataset_level_scaling_or_imputation": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {len(exchange)} development rows with {len(selected)} Phase 3A features")


if __name__ == "__main__":
    main()

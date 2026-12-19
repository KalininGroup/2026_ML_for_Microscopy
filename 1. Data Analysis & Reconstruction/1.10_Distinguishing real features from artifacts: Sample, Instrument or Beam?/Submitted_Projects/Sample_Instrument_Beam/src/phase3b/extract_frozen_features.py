"""Apply the frozen 26-feature interface to development or test cases.

The 20 Phase 2 features are taken from the committed Phase 2 table
(`results/phase2/features_v2_all_cases.csv`, which already covers all 90
cases), optionally after verifying them against an independent re-extraction.
The six Phase 3A features are computed with the unchanged frozen extractor
`src.phase3a2.physics_features.extract_phase3a_features`.

The output follows the Phase 3A exchange layout exactly:
`case, specimen, <26 numeric features in frozen order>, phase3a_valid,
phase3a_missing_reason`.  No labels are read or written.

Usage::

    python -m src.phase3b.extract_frozen_features --split test
    python -m src.phase3b.extract_frozen_features --split dev   # reproducibility check
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase3b.config import CASES_CSV, DATA, FEATURES_DIR, PHASE2_FEATURES_CSV
from src.phase3b.data import load_schema


def _extract_one(case: dict) -> dict:
    # Import inside the worker so the frozen module is loaded per process.
    from src.phase3a2.physics_features import extract_phase3a_features

    loaded = np.load(DATA / case["file"])
    try:
        values, _ = extract_phase3a_features(
            loaded["frames"].astype(float),
            loaded["stage_nm"].astype(float),
            float(case["pixel_A"]),
            float(case["frame_interval_s"]),
            float(case["dose_e_per_A2_per_s"]),
        )
        return {"case": case["case"], "values": values, "error": ""}
    except Exception as exc:  # explicit missingness, mirroring Phase 3A.2
        return {"case": case["case"], "values": {}, "error": f"{type(exc).__name__}: {exc}"}


def extract(split: str, workers: int = 4) -> pd.DataFrame:
    schema = load_schema()
    phase2_names = schema["phase2"]
    phase3a_names = schema["phase3a"]
    cases = [row for row in csv.DictReader(CASES_CSV.open(encoding="utf-8")) if row["split"] == split]
    phase2 = pd.read_csv(PHASE2_FEATURES_CSV).set_index("case")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = {r["case"]: r for r in pool.map(_extract_one, cases)}

    rows = []
    for case in cases:
        result = results[case["case"]]
        values = result["values"]
        p3 = {name: float(values.get(name, np.nan)) for name in phase3a_names}
        valid = not result["error"] and all(np.isfinite(v) for v in p3.values())
        reason = result["error"] or ("" if valid else "non-finite accepted measurement")
        base = phase2.loc[case["case"]]
        rows.append(
            {
                "case": case["case"],
                "specimen": case["specimen"],
                **{name: float(base[name]) for name in phase2_names},
                **p3,
                "phase3a_valid": bool(valid),
                "phase3a_missing_reason": reason,
            }
        )
        print(f"{case['case']} {'ok' if valid else reason}", flush=True)
    return pd.DataFrame(rows).sort_values("case").reset_index(drop=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out = args.out or FEATURES_DIR / f"{args.split}_features_frozen26.csv"
    table = extract(args.split, args.workers)
    table.to_csv(out, index=False)
    manifest = {
        "split": args.split,
        "n_cases": int(len(table)),
        "n_valid": int(table["phase3a_valid"].sum()),
        "phase2_source": str(PHASE2_FEATURES_CSV.relative_to(PHASE2_FEATURES_CSV.parents[2])),
        "phase2_source_sha256": sha256(PHASE2_FEATURES_CSV),
        "phase3a_extractor": "src.phase3a2.physics_features.extract_phase3a_features (unchanged)",
        "contains_labels": False,
        "contains_predictions": False,
        "output_sha256": sha256(out),
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

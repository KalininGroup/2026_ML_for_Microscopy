"""Check that the official scorer accepts ``submission/predictions.csv`` (format check only).

Usage::

    python -m src.phase3b.scorer_acceptance

Test labels are not available, and must not be guessed. The check therefore runs the unchanged official
``score_origin.py`` against a *placeholder* truth file. It contains the official test case IDs, splits and
specimens from ``cases.csv``, with a constant dummy origin ("sample") in place of any real label.

The resulting score is meaningless and is not reported as performance. The check passes only if:
* the scorer runs without error;
* it scores exactly the 60 official test cases;
* every one of them receives a valid prediction from the file, parsed with ``csv.DictReader`` exactly as the
  scorer does.

Output: ``results/phase3b/final/official_scorer_acceptance.json``.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from src.phase3b.config import CASES_CSV, OFFICIAL_CHALLENGE, ORIGINS, RESULTS, SUBMISSION_DIR

SUBMISSION = SUBMISSION_DIR / "predictions.csv"
OUT = RESULTS / "final" / "official_scorer_acceptance.json"


def main() -> None:
    with open(CASES_CSV, newline="") as f:
        test_rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    with open(SUBMISSION, newline="") as f:
        pred = {r["case"]: r["origin"] for r in csv.DictReader(f)}  # identical parsing to score_origin.py
    missing = [r["case"] for r in test_rows if r["case"] not in pred]
    invalid = sorted({v for v in pred.values() if v not in ORIGINS})
    extra = sorted(set(pred) - {r["case"] for r in test_rows})

    with tempfile.TemporaryDirectory() as tmp:
        truth = Path(tmp) / "placeholder_truth.csv"
        with open(truth, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["case", "split", "specimen", "origin"])
            w.writeheader()
            for r in test_rows:  # placeholder origin; NOT a label, NOT inferred
                w.writerow({"case": r["case"], "split": "test", "specimen": r["specimen"], "origin": "sample"})
        out = subprocess.run([sys.executable, str(OFFICIAL_CHALLENGE / "score_origin.py"), str(SUBMISSION),
                              str(truth)], capture_output=True, text=True, check=True).stdout.strip()
    parsed = ast.literal_eval(out)
    ok = parsed["cases"] == 60 == len(test_rows) and not missing and not invalid and not extra
    record = {
        "purpose": "format acceptance only; placeholder truth with a constant dummy origin; score is meaningless",
        "submission": str(SUBMISSION.relative_to(SUBMISSION_DIR.parent)),
        "submission_sha256": hashlib.sha256(SUBMISSION.read_bytes()).hexdigest(),
        "official_scorer": str((OFFICIAL_CHALLENGE / "score_origin.py").relative_to(SUBMISSION_DIR.parent)),
        "scorer_ran": True,
        "cases_scored": parsed["cases"],
        "test_cases_without_prediction": missing,
        "invalid_labels": invalid,
        "unknown_case_ids": extra,
        "accepted": ok,
    }
    OUT.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    if not ok:
        raise SystemExit("official scorer acceptance check failed")


if __name__ == "__main__":
    main()

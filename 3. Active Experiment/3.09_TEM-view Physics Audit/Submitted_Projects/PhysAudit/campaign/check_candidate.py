"""Trusted check process for one isolated code revision. No credentials in its environment."""

import json
import sys
import tempfile
from pathlib import Path

from verify_patches import PATCHES, controls, replay

from mic3.validator.gate import replay_metric

if __name__ == "__main__":
    proof = json.loads(sys.stdin.read())
    measured = replay_metric(proof["finding"]["repro_code"])
    passed = abs(measured["metric"]) <= proof["tolerance"]
    result = dict(metric=measured["metric"], within_tolerance=passed)
    if passed and "tests" in proof:
        checks = {}
        for name in ("witness", "control"):
            test = proof["tests"][name]
            metric = replay_metric(test["code"])["metric"]
            checks[name] = dict(metric=metric, passed=abs(metric) <= test["tolerance"])
        passed = all(row["passed"] for row in checks.values())
        result["independent"] = dict(after="PASS" if passed else "FAIL", checks=checks)
    if passed and "tests" not in proof:
        patch = next(p for p in PATCHES if p.name.startswith(proof["issue"] + "-"))
        result["independent"] = replay(True, [patch])[patch.stem]
    if passed:
        with tempfile.TemporaryDirectory() as work:
            result["controls"] = controls(Path(work))
    print(json.dumps(result, allow_nan=False))

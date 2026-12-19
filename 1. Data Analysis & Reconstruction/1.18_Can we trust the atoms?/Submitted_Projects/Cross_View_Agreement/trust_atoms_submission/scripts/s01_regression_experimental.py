"""Technical regression check: official baseline on the 10 experimental images vs Pampam's CSVs.

Uses the unmodified official run_baselines (default detector). No parameter is tuned and
no fusion/confidence is computed on experimental data here.
"""
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trust_atoms import core  # noqa: E402,F401
from atoms_challenge.run import run_baselines  # noqa: E402

OUT = ROOT / "outputs" / "regression_experimental"
PAMPAM = ROOT.parent / "Pampam"
t0 = time.time()
if not (OUT / "per_image.csv").exists():
    run_baselines(str(ROOT / "data/prepared/experimental"), str(OUT), split="test")
runtime = time.time() - t0


def rows(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


new_pi, old_pi = rows(OUT / "per_image.csv"), rows(PAMPAM / "per_image.csv")
new_pr, old_pr = rows(OUT / "predictions.csv"), rows(PAMPAM / "predictions.csv")
issues, max_diff = [], 0.0
key = lambda r: (r["image_id"], r["method"])
old_map = {key(r): r for r in old_pi}
for r in new_pi:
    o = old_map.get(key(r))
    if o is None:
        issues.append(f"missing {key(r)}"); continue
    for k in ("tp", "fp", "fn"):
        if r[k] != o[k]:
            issues.append(f"{key(r)} {k} {r[k]} != {o[k]}")
    for k in ("image_confidence", "f1", "mean_error_px", "median_error_px", "matched_distance_sum_px"):
        d = abs(float(r[k]) - float(o[k]))
        max_diff = max(max_diff, d)
if len(new_pr) != len(old_pr):
    issues.append(f"prediction rows {len(new_pr)} != {len(old_pr)}")
pred_diff = 0.0
for a, b in zip(new_pr, old_pr):
    if (a["image_id"], a["method"]) != (b["image_id"], b["method"]):
        issues.append("prediction order differs"); break
    pred_diff = max(pred_diff, *(abs(float(a[k]) - float(b[k])) for k in ("x", "y", "confidence")))
summary = json.loads((OUT / "summary.json").read_text())
res = {"status": "PASS" if not issues and max_diff < 1e-9 and pred_diff < 1e-9 else "FAIL",
       "issues": issues, "max_abs_diff_per_image_metrics": max_diff,
       "max_abs_diff_predictions": pred_diff,
       "pooled": {m: summary["methods"][m]["all_images"] for m in summary["methods"]},
       "runtime_s": round(runtime, 2)}
(ROOT / "logs" / "regression_experimental.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
sys.exit(0 if res["status"] == "PASS" else 1)

"""Print results tables for the verified-stop experiments.

Usage:
    python scripts/summarize_verified.py            # 5-fold CV  (outputs/baselines)
    python scripts/summarize_verified.py --session  # session split (outputs/baselines_session)
"""
import argparse, json
from pathlib import Path
import numpy as np

METHODS = ["hill_climb", "hill_climb_verified", "quadratic_line_search",
           "quadratic_line_search_budgetstop", "quadratic_line_search_verified_nobudget",
           "quadratic_line_search_verified", "quadratic_line_search_verified_strict", "hill_climb_verified_strict"]
KEYS = ["success", "within_1", "wrong_spot", "never_terminate", "left_area", "mean_requests"]

ap = argparse.ArgumentParser()
ap.add_argument("--session", action="store_true")
a = ap.parse_args()
root = Path("outputs/baselines_session" if a.session else "outputs/baselines")

for cap, sub in ((50, "methods"), (25, "methods_b25")):
    print(f"\n=== cap {cap} ({'session macro = mean over folds' if a.session else 'macro over held-out volumes'}) ===")
    print(f"{'method':42s} " + " ".join(f"{k[:10]:>10s}" for k in KEYS) + "  folds")
    for m in METHODS:
        folds = sorted((root / sub / m).glob("fold*/budget_curve.json"))
        if not folds:
            continue
        rows = [json.loads(f.read_text())[str(cap)]["macro"] for f in folds]
        if a.session:
            vals = {k: np.mean([r[k] for r in rows]) for k in KEYS}
            sd = np.std([r["success"] for r in rows])
        else:  # 8 volumes per fold, so the mean of fold macros = macro over volumes
            vals = {k: np.mean([r[k] for r in rows]) for k in KEYS}
            sd = np.std([r["success"] for r in rows])
        print(f"{m:42s} " + " ".join(f"{vals[k]:10.3f}" for k in KEYS) + f"  {len(rows)} (sd {sd:.3f})")

# success at every budget (for the success-vs-steps curve), from the cap-50 run
print("\n=== success vs budget (hyperparameters selected at cap 50) ===")
for m in METHODS:
    folds = sorted((root / "methods" / m).glob("fold*/budget_curve.json"))
    if not folds:
        continue
    curves = [json.loads(f.read_text()) for f in folds]
    budgets = sorted(int(b) for b in curves[0])
    print(f"{m:42s} " + " ".join(f"b{b}={np.mean([c[str(b)]['macro']['success'] for c in curves]):.3f}" for b in budgets))

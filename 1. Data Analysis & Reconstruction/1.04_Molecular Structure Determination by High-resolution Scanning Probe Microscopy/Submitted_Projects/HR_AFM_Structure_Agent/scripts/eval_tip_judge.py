"""How well can we tell Close / Far / Good tip heights? Scored on Zahl's CPTsample labels.

Uses the crops that `make eval-cpt` saved to results/eval_coco/crops/<Close|Far|Good>/*.npy.

    python scripts/eval_tip_judge.py                    # label-free baseline only (free)
    python scripts/eval_tip_judge.py --claude --n 10    # + Claude (fast model), 10 crops per class

Baseline = logistic regression on sharpness features, 5-fold cross-validated.
Claude = zero-shot judge from src/hrafm/distance.py (Haiku by default; --model to override).
Prints accuracy with a Wilson 95% interval and a confusion matrix; writes results/tip_judge/*.csv
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from hrafm.distance import sharpness  # noqa: E402

LABELS = ["Close", "Good", "Far"]
MAP = {"close": "Close", "ideal": "Good", "far": "Far"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def report(name: str, y_true, y_pred) -> None:
    y_true, y_pred = list(y_true), list(y_pred)
    k = sum(a == b for a, b in zip(y_true, y_pred))
    lo, hi = wilson(k, len(y_true))
    print(f"\n{name}: accuracy {k}/{len(y_true)} = {k / max(len(y_true), 1):.2f} "
          f"(95% CI {lo:.2f}-{hi:.2f})")
    cm = pd.crosstab(pd.Series(y_true, name="true"), pd.Series(y_pred, name="pred"))
    print(cm.to_string())


ap = argparse.ArgumentParser()
ap.add_argument("--crops", default=None)
ap.add_argument("--claude", action="store_true")
ap.add_argument("--n", type=int, default=10, help="crops per class sent to Claude")
ap.add_argument("--model", default=None)
ap.add_argument("--models", default=None,
                help="comma list to compare on the SAME sample, e.g. claude-haiku-5-5,claude-sonnet-5-5")
ap.add_argument("--shots", type=int, default=0, help="labelled example crops per class in the prompt")
ap.add_argument("--raw", action="store_true", help="use unsmoothed crops_raw/ (recommended for Claude)")
ap.add_argument("--min-size", type=int, default=24, help="skip crops smaller than this (px)")
ap.add_argument("--out", default="results/tip_judge")
a = ap.parse_args()

a.crops = a.crops or ("results/eval_coco/crops_raw" if a.raw else "results/eval_coco/crops")
rows = []
for lab in LABELS:
    for f in sorted(Path(a.crops, lab).glob("*.npy")):
        img = np.load(f)
        if min(img.shape) < a.min_size:
            continue
        rows.append({"file": str(f), "label": lab, **sharpness(img)})
if not rows:
    sys.exit("No crops found. Run `make eval-cpt` first.")
df = pd.DataFrame(rows)
print("crops per class:", df.label.value_counts().to_dict())
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

# --- baseline: logistic regression on sharpness features, cross-validated
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X = df[["laplace_var", "hf_ratio", "contrast"]].to_numpy()
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
df["baseline"] = cross_val_predict(clf, X, df.label, cv=StratifiedKFold(5, shuffle=True, random_state=0))
report("Baseline (sharpness features, 5-fold CV)", df.label, df.baseline)
print("majority-class accuracy for reference:", round(df.label.value_counts(normalize=True).max(), 2))

# --- Claude judge(s) on the same balanced sample (few-shot examples held out from the sample)
if a.claude:
    from hrafm.distance import judge_with_claude
    from hrafm.models import pick
    from anthropic import Anthropic
    from hrafm.cost_guard import Guard
    guard = Guard(Anthropic())
    shots, pool = [], df
    if a.shots:
        ex = pd.concat([g.sample(min(a.shots, len(g)), random_state=1) for _, g in df.groupby("label")])
        shots = [(np.load(r.file), r.label) for _, r in ex.iterrows()]
        pool = df.drop(ex.index)
    sample = pd.concat([g.sample(min(a.n, len(g)), random_state=0) for _, g in pool.groupby("label")])
    models = (a.models.split(",") if a.models else [a.model or pick("fast")])
    summary = []
    for m in models:
        print(f"\n== {m}: {len(sample)} crops, {a.shots} shot(s) per class, crops={a.crops}")
        preds, cost = [], 0.0
        for _, r in sample.iterrows():
            try:
                res = judge_with_claude(np.load(r.file), m, guard=guard, examples=shots)
            except Exception as e:  # one bad model must not stop the comparison
                res = {"stop_reason": "error", "reason": str(e)[:160]}
                if "not_found" in str(e) or "model" in str(e).lower() and "404" in str(e):
                    print(f"{m}: model not available, skipping"); preds.append("?"); break
            preds.append(MAP.get(str(res.get("distance", "")).lower(), "?"))
            cost += res.get("cost_usd") or 0
            print(json.dumps({"file": Path(r.file).name, "true": r.label, "pred": preds[-1],
                              "conf": res.get("confidence"), "cost_usd": res.get("cost_usd"),
                              **({"stop": res["stop_reason"]} if res.get("stop_reason") else {}),
                              **({"reason": res["reason"]} if res.get("reason") else {})}))
            if res.get("stop_reason") == "daily_budget_reached":
                print("daily budget reached: stopping"); break
        s_ = sample.iloc[: len(preds)].assign(pred=preds)
        report(f"{m} ({a.shots}-shot)", s_.label, s_.pred)
        k = int((s_.label == s_.pred).sum())
        summary.append({"model": m, "shots": a.shots, "correct": k, "n": len(s_),
                        "accuracy": round(k / max(len(s_), 1), 2), "cost_usd": round(cost, 4)})
        s_.to_csv(out / f"judge_{m}_{a.shots}shot.csv", index=False)
    report("Baseline on the same sample", sample.label, sample.baseline)
    print("\nSUMMARY (same sample for every model):")
    print(pd.DataFrame(summary).to_string(index=False))
    pd.DataFrame(summary).to_csv(out / "model_comparison.csv", index=False)

df.to_csv(out / "baseline.csv", index=False)
print(f"\nwrote {out}/")

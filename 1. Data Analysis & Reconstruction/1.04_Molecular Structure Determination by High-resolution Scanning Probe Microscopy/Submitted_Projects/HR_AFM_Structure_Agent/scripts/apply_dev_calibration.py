"""Apply a dev-fitted confidence calibration (confidence_signals.py -> auroc_platt.json) UNCHANGED to a test run.
Nothing is fitted on test: the signal choice and the Platt (a, b) come from the json.

  python scripts/apply_dev_calibration.py results/v1.1/dev_calibration/auroc_platt.json \
      --test results/eval/night_A2_test --out results/v1.1/calibration_test

Test set = exact, answered cases of the run's per_case.csv (same set as results/final/calibration.json test_exact).
Cases where the chosen signal cannot be computed from predictions.jsonl are counted and left out (reported).
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from hrafm import evaluate as E                     # noqa: E402
import confidence_signals as C                      # noqa: E402

SIGNAL_FN = {"a_agent_conf": C.agent_conf, "b_physics_margin": C.physics_margin,
             "c_height_consistency": C.height_consistency}


def calibrated(platt: dict, s: float) -> float:
    if platt["input"] == "logit(signal)":
        return float(E.platt_apply([s], platt["a"], platt["b"])[0])
    return 1.0 / (1.0 + math.exp(-(platt["a"] * s + platt["b"])))


def metrics(conf, hit) -> dict:
    return {"n": len(conf), "ece": E.ece(list(conf), list(hit))[0], "brier": E.brier(list(conf), list(hit)),
            "mean_conf": round(float(np.mean(conf)), 3), "accuracy": round(float(np.mean(hit)), 3)}


def apply(fit: dict, preds: dict[str, dict], per_case: pd.DataFrame) -> dict:
    sig, platt = fit["best_signal"], fit["platt"]
    pc = per_case[(per_case.kind == "exact") & per_case.answered.astype(str).eq("True")]
    hit_all = pc.correct.astype(str).eq("True").tolist()
    rows, missing = [], []
    for cid, hit, conf in zip(pc.case_id, hit_all, pc.conf):
        s = SIGNAL_FN[sig](preds.get(cid, {}))
        if s is None:
            missing.append(cid); continue
        rows.append((cid, bool(hit), float(conf), s, calibrated(platt, s)))
    out = {"signal": sig, "platt": platt, "n_exact_answered": len(pc), "n_missing_signal": len(missing),
           "missing": missing}
    if rows:
        hit = [r[1] for r in rows]
        out["stated"] = metrics([r[2] for r in rows], hit)
        out["calibrated"] = metrics([r[4] for r in rows], hit)
        out["auroc_test_signal"] = C.auroc([int(h) for h in hit], [r[3] for r in rows])
        out["per_case"] = [{"case_id": r[0], "correct": r[1], "stated": round(r[2], 4), "signal": round(r[3], 5),
                            "calibrated": round(r[4], 4)} for r in rows]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit", help="auroc_platt.json from confidence_signals.py (dev only)")
    ap.add_argument("--test", default="results/eval/night_A2_test")
    ap.add_argument("--out", default="results/v1.1/calibration_test")
    a = ap.parse_args()
    fit = json.loads(Path(a.fit).read_text())
    if "best_signal" not in fit or "a" not in fit.get("platt", {}):
        sys.exit(f"no usable dev fit in {a.fit}: {fit.get('platt')}")
    run = Path(a.test)
    preds = {d["case_id"]: d for d in map(json.loads, open(run / "predictions.jsonl"))}
    res = apply(fit, preds, pd.read_csv(run / "per_case.csv"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "calibration_test.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "per_case"}, indent=2))


if __name__ == "__main__":
    main()

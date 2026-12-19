"""Per-case confidence signals + AUROC on the DEV split (never reads test cases).

  python scripts/confidence_signals.py results/eval/night_A1_dev_v23 results/eval/dev_calib_v10 --out results/dev_calibration

Signals (higher = more likely correct):
  a  agent confidence      predictions.jsonl: confidence.whole (falls back to mean of the confidence values)
  b  physics margin        ssim(top) - ssim(2nd). From `ranking` if stored, else T*ln(p1/p2) of the stored
                           candidate probabilities (p = softmax(ssim/T), T = 0.02 in rank.rank) - identical.
  c  height consistency    k/3 from heights_near_best of the top candidate = at how many of the 3 tip heights its
                           score is within 0.02 of its own best. Needs `ranking` (runs made after run_eval stores it).
Correctness: E.correct(best_against(top candidate, refs, kind)), exact refs only (benchmark_cases.csv, dev rows).
"""
import argparse, csv, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hrafm import evaluate as E  # noqa: E402

T_RANK = 0.02
SIGNALS = ("a_agent_conf", "b_physics_margin", "c_height_consistency")


def agent_conf(d: dict):
    c = d.get("confidence")
    if isinstance(c, dict):
        if isinstance(c.get("whole"), (int, float)):
            return float(c["whole"])
        v = [x for x in c.values() if isinstance(x, (int, float))]
        return float(np.mean(v)) if v else None
    return float(c) if isinstance(c, (int, float)) else None


def physics_margin(d: dict):
    rk = d.get("ranking") or []
    ok = [r for r in rk if r.get("ssim") is not None]
    if len(ok) >= 2:
        return float(ok[0]["ssim"] - ok[1]["ssim"])
    p = [c["p"] for c in (d.get("candidates") or []) if c.get("p")]
    if len(p) >= 2 and p[1] > 0 and p[0] > 0:
        return float(T_RANK * math.log(p[0] / p[1]))
    return None


def height_consistency(d: dict):
    rk = d.get("ranking") or []
    if not rk or not rk[0].get("heights_near_best"):
        return None
    k, n = str(rk[0]["heights_near_best"]).split("/")
    return int(k) / int(n)


def case_rows(pred_path: Path, refs: dict, run: str) -> list[dict]:
    rows = []
    for line in open(pred_path):
        d = json.loads(line)
        cid = d["case_id"]
        if cid not in refs:
            raise SystemExit(f"{cid} in {pred_path} is not a dev exact case - refusing (dev only)")
        cands = d.get("candidates") or []
        if not cands:
            continue
        r = refs[cid]
        top = E.best_against(cands[0]["smiles"], r["ref_smiles"].split("|"), r["ref_kind"])
        rows.append({"run": run, "case_id": cid, "correct": int(E.correct(top, r["ref_kind"])),
                     "a_agent_conf": agent_conf(d), "b_physics_margin": physics_margin(d),
                     "c_height_consistency": height_consistency(d), "abstain": int(bool(d.get("abstain")))})
    return rows


def auroc(y, s) -> float | None:
    y, s = np.asarray(y, int), np.asarray(s, float)
    if len(set(y)) < 2:
        return None
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def auroc_ci(y, s, n=2000, seed=0):
    rng, y, s, vals = np.random.default_rng(seed), np.asarray(y), np.asarray(s), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        a = auroc(y[i], s[i])
        if a is not None:
            vals.append(a)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) > 50 else None


def platt(y, s, prob_like: bool):
    """Logistic fit of correctness on the signal (logit(signal) when it is a probability), L2 C=1 like E.platt_fit."""
    if prob_like:
        a, b = E.platt_fit(list(s), [bool(v) for v in y])
        return {"a": a, "b": b, "input": "logit(signal)"}
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1.0).fit(np.asarray(s, float).reshape(-1, 1), np.asarray(y, int))
    return {"a": float(m.coef_[0, 0]), "b": float(m.intercept_[0]), "input": "raw signal"}


def analyse(rows: list[dict]) -> dict:
    out = {"n_cases": len(rows), "n_correct": int(sum(r["correct"] for r in rows)), "signals": {}}
    for sg in SIGNALS:
        R = [r for r in rows if r[sg] is not None]
        y, s = [r["correct"] for r in R], [r[sg] for r in R]
        out["signals"][sg] = {"n": len(R), "n_correct": int(sum(y)), "auroc": auroc(y, s),
                              "auroc_CI95_bootstrap": auroc_ci(y, s) if len(R) >= 5 else None}
    ranked = [(v["auroc"], k) for k, v in out["signals"].items() if v["auroc"] is not None]
    if ranked:
        best = max(ranked)[1]   # chosen on dev only
        R = [r for r in rows if r[best] is not None]
        y, s = [r["correct"] for r in R], [r[best] for r in R]
        out["best_signal"] = best
        try:
            out["platt"] = {"signal": best, "n": len(R), **platt(y, s, best != "b_physics_margin")}
        except ValueError as e:
            out["platt"] = {"error": str(e)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="results/eval/<run> dirs holding predictions.jsonl (dev runs only)")
    ap.add_argument("--benchmark", default="references/benchmark_cases.csv")
    ap.add_argument("--out", default="results/dev_calibration")
    a = ap.parse_args()
    refs = {r["case_id"]: r for r in csv.DictReader(open(a.benchmark))
            if r["split"] == "dev" and r["ref_kind"] == "exact" and r["ref_smiles"]}
    rows = []
    for run in a.runs:
        rows += case_rows(Path(run) / "predictions.jsonl", refs, Path(run).name)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "signals_per_case.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "case_id", "correct", *SIGNALS, "abstain"])
        w.writeheader(); w.writerows(rows)
    res = analyse(rows)
    (out / "auroc_platt.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

"""`make eval`: grounded planner vs ablation vs blind sweeper on the injected-bug twin benchmark.

Metrics (per arm, mean over object seeds):
  * valid_hypothesis_rate — fraction of the arm's hypotheses that pass the literature-first gate;
  * detection_rate — fraction of buggy twins where at least one hypothesis that *should* see the bug is discrepant;
  * false_positive_rate — fraction of hypotheses flagged discrepant on the bug-free twin;
  * any_flag_rate_buggy — fraction of buggy twins with any discrepant hypothesis (untargeted detection);
  * excluded_points — sampling-control exclusions (grounded arms only).
Results go to results/eval_summary.json and (if reachable) MLflow over its REST API.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from mic3.audit.hypothesis import Hypothesis, HypothesisValidationError, Registry
from mic3.audit.runner import SweepRunner
from mic3.evals.benchmark import TWINS
from mic3.evals.planners import grounded_specs, no_controls, run_blind

ARMS = ("grounded", "grounded_no_controls", "blind", "blind_selfcal")


def mean_ci95(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return mean, 0.0
    return mean, float(1.96 * np.std(arr, ddof=1) / math.sqrt(len(arr)))


def _gate_valid(spec: dict) -> bool:
    try:
        Hypothesis.from_dict({**spec, "id": "", "registered_at": "", "predictions": [], "content_hash": ""}).validate()
        return True
    except HypothesisValidationError:
        return False


def _blind_spec(spec: dict) -> dict:
    """What the blind sweeper actually has: no citation, no passage, no controls."""
    s = json.loads(json.dumps(spec))
    s["citation"] = {"source": "memory", "paper_id": "", "url": "", "title": ""}
    s["passage"], s["controls"] = "", []
    return s


def evaluate(seeds: list[int], n: int = 256, workdir: Path | None = None) -> dict:
    specs = grounded_specs()
    tmp = Path(workdir or tempfile.mkdtemp(prefix="mic3-eval-"))
    regs = {"grounded": Registry(tmp / "grounded", tmp / "prov_g.jsonl"),
            "grounded_no_controls": Registry(tmp / "ablation", tmp / "prov_a.jsonl")}
    ids = {"grounded": {k: regs["grounded"].register(s).id for k, s in specs.items()},
           "grounded_no_controls": {k: regs["grounded_no_controls"].register(no_controls(s)).id for k, s in specs.items()}}
    per_seed = {arm: {"detection": [], "fp": [], "any_flag": [], "excluded": []} for arm in ARMS}
    table = []
    for seed in seeds:
        stats = {arm: {"det": 0, "nbug": 0, "fp": 0, "nfp": 0, "any": 0, "exc": 0} for arm in ARMS}
        for twin in TWINS:
            row = {"seed": seed, "twin": twin.key}
            for arm in ARMS:
                verdicts = {}
                for key, spec in specs.items():
                    inst = twin.make(seed, n)
                    if arm.startswith("blind"):
                        verdicts[key] = run_blind(inst, spec, key, selfcal=arm == "blind_selfcal")["verdict"]
                    else:
                        res = SweepRunner(inst, regs[arm], raw_dir=None).run(ids[arm][key])
                        verdicts[key] = res.verdict
                        stats[arm]["exc"] += sum(1 for p in res.points if p.excluded)
                flagged = {k for k, v in verdicts.items() if v == "discrepant"}
                row[arm] = verdicts
                s = stats[arm]
                if twin.key == "correct":
                    s["fp"] += len(flagged)
                    s["nfp"] += len(specs)
                else:
                    s["nbug"] += 1
                    s["det"] += bool(flagged & set(twin.affects))
                    s["any"] += bool(flagged)
            table.append(row)
        for arm in ARMS:
            s = stats[arm]
            per_seed[arm]["detection"].append(s["det"] / s["nbug"])
            per_seed[arm]["fp"].append(s["fp"] / s["nfp"])
            per_seed[arm]["any_flag"].append(s["any"] / s["nbug"])
            per_seed[arm]["excluded"].append(s["exc"])
    summary = {"status": "ok", "benchmark": "SyntheticTEM injected-bug twins", "n_twins": len(TWINS),
               "seeds": seeds, "grid_px": n, "arms": {}}
    for arm in ARMS:
        hyp_specs = list(specs.values()) if not arm.startswith("blind") else [_blind_spec(s) for s in specs.values()]
        d = per_seed[arm]
        summary["arms"][arm] = {
            "valid_hypothesis_rate": float(np.mean([_gate_valid(s) for s in hyp_specs])),
            "detection_rate": dict(zip(("mean", "ci95"), mean_ci95(d["detection"]))),
            "false_positive_rate": dict(zip(("mean", "ci95"), mean_ci95(d["fp"]))),
            "any_flag_rate_buggy": dict(zip(("mean", "ci95"), mean_ci95(d["any_flag"]))),
            "excluded_points_per_seed": float(np.mean(d["excluded"])),
        }
    summary["table"] = table
    if workdir is None:
        shutil.rmtree(tmp, ignore_errors=True)
    return summary


# ------------------------------------------------------------------------------------------------------------
# MLflow over REST (no client dependency)
# ------------------------------------------------------------------------------------------------------------
def _post(base: str, path: str, payload: dict) -> dict:
    req = urllib.request.Request(f"{base}/api/2.0/mlflow/{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read() or b"{}")


def log_mlflow(summary: dict) -> str | None:
    base = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000").rstrip("/")
    name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "mic3-temview-audit")
    try:
        try:
            with urllib.request.urlopen(f"{base}/api/2.0/mlflow/experiments/get-by-name?experiment_name={name}",
                                        timeout=10) as r:
                exp_id = json.loads(r.read())["experiment"]["experiment_id"]
        except Exception:  # noqa: BLE001
            exp_id = _post(base, "experiments/create", {"name": name})["experiment_id"]
        now = int(time.time() * 1000)
        run_ids = []
        for arm, m in summary["arms"].items():
            run = _post(base, "runs/create", {"experiment_id": exp_id, "start_time": now, "run_name": f"eval-{arm}",
                                              "tags": [{"key": "arm", "value": arm},
                                                       {"key": "benchmark", "value": summary["benchmark"]}]})
            rid = run["run"]["info"]["run_id"]
            metrics = [{"key": "valid_hypothesis_rate", "value": m["valid_hypothesis_rate"], "timestamp": now, "step": 0}]
            for k in ("detection_rate", "false_positive_rate", "any_flag_rate_buggy"):
                metrics += [{"key": k, "value": m[k]["mean"], "timestamp": now, "step": 0},
                            {"key": f"{k}_ci95", "value": m[k]["ci95"], "timestamp": now, "step": 0}]
            metrics.append({"key": "excluded_points_per_seed", "value": m["excluded_points_per_seed"],
                            "timestamp": now, "step": 0})
            params = [{"key": "seeds", "value": ",".join(map(str, summary["seeds"]))},
                      {"key": "n_twins", "value": str(summary["n_twins"])}, {"key": "grid_px", "value": str(summary["grid_px"])}]
            _post(base, "runs/log-batch", {"run_id": rid, "metrics": metrics, "params": params})
            _post(base, "runs/update", {"run_id": rid, "status": "FINISHED", "end_time": int(time.time() * 1000)})
            run_ids.append(rid)
        return exp_id
    except Exception as e:  # noqa: BLE001
        print(f"[mlflow] logging skipped: {e}")
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Grounded vs blind audit planners on injected-bug twins.")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(1, 13)))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--output", type=Path, default=Path("results/eval_summary.json"))
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    summary = evaluate(a.seeds, a.n)
    if not a.no_mlflow:
        summary["mlflow_experiment_id"] = log_mlflow(summary)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["arms"], indent=2))


if __name__ == "__main__":
    main()

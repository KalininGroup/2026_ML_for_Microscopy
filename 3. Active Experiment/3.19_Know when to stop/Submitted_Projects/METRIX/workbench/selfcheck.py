"""Self-check for the METRIX Workbench engine adapter (read-only, no server needed).

Runs the real frozen v1 engine through ``workbench.engine_adapter`` for all 12 ROIs,
replays the frozen policy step by step, compares every field with the frozen
``results/v1_outer/rows.csv`` and (if the evaluation layer is available) checks the
evaluation-only output against the same rows.  Exit code 0 = all checks passed.

Usage (from the repository clone):
    C:\\Python314\\python.exe workbench\\selfcheck.py [--refit]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

WORKBENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = WORKBENCH_DIR.parent
for _p in (str(REPO_ROOT), str(WORKBENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from workbench.benchmark import benchmark_public  # noqa: E402
from workbench.engine_adapter import POLICY_NAME, ObservationEngine, resolve_paths  # noqa: E402
from workbench.evaluation import EvaluationService  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Ignore the fold-model cache and refit with fit_final_v1")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    args = parser.parse_args()

    paths = resolve_paths(args.data_dir, args.results_dir)
    print(f"data_dir={paths.data_dir}")
    print(f"results_dir={paths.results_dir}")
    engine = ObservationEngine(paths, verify=False)
    engine.warmup(force_refit=args.refit)
    print(f"cache_loaded={engine.cache_status.get('loaded')} cache_saved={engine.cache_status.get('saved')}")
    v = engine.verification
    print(f"engine verification vs rows.csv: checked={v['checked']} matched={v['matched']} mismatches={len(v['mismatches'])}")
    for fold in engine.folds_public():
        print(f"  fold held_out={fold['held_out']} train={fold['training_specimens']} se_offset_pp={fold['se_offset_pp']:.4f}")

    rows_path = paths.results_dir / "v1_outer" / "rows.csv"
    with rows_path.open(newline="", encoding="utf-8") as fh:
        rows = {r["roi"]: r for r in csv.DictReader(fh) if r["policy"] == POLICY_NAME}

    eval_service = EvaluationService(engine)
    problems: list[str] = []
    print("\nROI                              action   reason                              D_low    D_high   cost_proxy        eval_err_pp  wrong  outcome")
    for meta in engine.rois_public():
        roi = meta["roi"]
        session = engine.start(roi)
        session = engine.auto(session)
        pub = engine.public_state(session)
        # determinism: fresh session must give identical state
        session_b = engine.auto(engine.start(roi))
        pub_b = engine.public_state(session_b)
        if pub_b["history"] != pub["history"] or pub_b["decision"] != pub["decision"]:
            problems.append(f"{roi}: replay is not deterministic across fresh sessions")
        dec = session.final_decision
        row = rows[roi]
        checks = {
            "accepted": bool(dec["accepted"]) == (row["accepted"] == "True"),
            "reason": dec["reason"] == row["reason"],
            "requested": dec["requested"] == row["requested"],
            "cost_proxy": abs(float(dec["cost_proxy"]) - float(row["cost_proxy"])) < 1e-6,
            "prediction_fraction": abs(float(dec["prediction_fraction"]) - float(row["prediction_fraction"])) < 1e-12,
            "risk_at_stop_pp": abs(float(dec["risk_at_stop_pp"]) - float(row["risk_at_stop_pp"])) < 1e-9,
            "reliability_score": abs(float(dec["reliability_score"]) - float(row["reliability_score"])) < 1e-12,
            "stop_stage": dec["stop_stage"] == row["stop_stage"],
        }
        for key, ok in checks.items():
            if not ok:
                problems.append(f"{roi}: frozen rows.csv mismatch on {key}: engine={dec.get(key)!r} frozen={row[key]!r}")
        if float(pub["cost"]["cumulative_cost_proxy"]) != float(row["cost_proxy"]):
            problems.append(f"{roi}: cumulative cost {pub['cost']['cumulative_cost_proxy']} != rows.csv cost_proxy {row['cost_proxy']}")
        if dec["accepted"]:
            if pub["measurement"]["status"] != "accepted" or abs(pub["measurement"]["fraction"] - float(dec["prediction_fraction"])) > 1e-12:
                problems.append(f"{roi}: accepted measurement mismatch")
        else:
            if pub["measurement"]["status"] != "withheld" or pub["measurement"]["fraction"] is not None:
                problems.append(f"{roi}: abstained ROI must not expose a candidate measurement")
        ev = eval_service.evaluate(roi)
        a = ev["actual"]
        if abs(a["error_pp"] - float(row["error_pp"])) > 1e-9:
            problems.append(f"{roi}: evaluation error_pp {a['error_pp']} != rows.csv {row['error_pp']}")
        if abs(a["iou"] - float(row["iou"])) > 1e-12:
            problems.append(f"{roi}: evaluation IoU {a['iou']} != rows.csv {row['iou']}")
        if bool(a["wrong_stop"]) != (row["wrong_stop"] == "True"):
            problems.append(f"{roi}: evaluation wrong_stop {a['wrong_stop']} != rows.csv {row['wrong_stop']}")
        rel = {i["key"]: i["value"] for i in pub["reliability"]["indicators"]}
        print(
            f"{roi:32s} {pub['decision']['action']:8s} {dec['reason']:33s} {rel['mask_risk_low_se']:.4f}  "
            f"{('%.4f' % rel['mask_risk_high_se']) if rel['mask_risk_high_se'] is not None else '  N/A ':>7s}  "
            f"{pub['cost']['cumulative_cost_proxy']:>15,.1f}  {a['error_pp']:8.3f}    {str(a['wrong_stop']):5s}  {a['outcome_class']}"
        )

    bench = benchmark_public(paths.results_dir)
    if not bench.get("available"):
        problems.append(f"benchmark unavailable: {bench.get('error')}")
    else:
        k = bench["key_checks"]
        print(
            "\nbenchmark primary: coverage=%.4f n_accepted=%d accepted_macro_MAE=%.4f pp accepted_pooled_MAE=%.4f pp "
            "all_region_candidate_MAE=%.4f pp total_cost=%.1f"
            % (k["coverage"], k["n_accepted"], k["accepted_mae_macro_pp"], k["accepted_mae_pooled_pp"], k["all_region_mae_macro_pp"], k["total_cost_proxy_all_rois"])
        )
        cc = bench["crosscheck"]
        print(
            "benchmark crosscheck: policies_summary_vs_rows=%s (%d mismatches) summary_json_vs_rows=%s (%d mismatches) threshold=%s"
            % (cc["policies_summary_vs_rows_consistent"], len(cc["policies_summary_mismatches"]), cc["summary_json_vs_rows_consistent"], len(cc["summary_json_mismatches"]), bench["threshold_crosscheck"]["consistent"])
        )
        if not cc["policies_summary_vs_rows_consistent"]:
            problems.append("benchmark: policies_summary.csv disagrees with rows.csv")
        if not cc["summary_json_vs_rows_consistent"]:
            problems.append("benchmark: summary.json disagrees with rows.csv")
        if not bench["threshold_crosscheck"]["consistent"]:
            problems.append("benchmark: threshold sweep disagrees with threshold_sensitivity_rows.csv / policies_summary.csv")

    print("\nSELF-CHECK:", "PASS" if not problems else "FAIL")
    for p in problems:
        print("  -", p)
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())

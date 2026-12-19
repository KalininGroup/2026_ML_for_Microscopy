"""Retrospective/exploratory outer evaluation of METRIX-U1 (specimen-held-out folds).

Usage:  python claude_u1/run_u1_outer.py --data <processed dir> --frozen <michack3-work>/results --out claude_u1/results
Labels of the held-out specimen are read only by the evaluator AFTER all decisions of the fold.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from reliable_sem.core import Dataset  # noqa: E402
from reliable_sem.v1 import NormalizedStore  # noqa: E402
from metrix_u1 import (METHOD_ID, METHOD_VERSION, TAU_PRIMARY, TAU_SWEEP, GuardedStore,  # noqa: E402
                       SequentialStore, fit_u1, guarded_labels, infer_u1)

TOL = 5.0


def summarize(rows, err_key="error_pp", acc_key="accepted"):
    specs = sorted({r["specimen"] for r in rows})
    per = {}
    for s in specs:
        rs = [r for r in rows if r["specimen"] == s]
        acc = [r for r in rs if r[acc_key]]
        per[s] = {
            "n": len(rs), "n_accepted": len(acc),
            "all_mae": float(np.mean([r[err_key] for r in rs])),
            "acc_mae": float(np.mean([r[err_key] for r in acc])) if acc else None,
            "wrong": sum(r[err_key] > TOL for r in acc),
            "cost": float(sum(r["cost_proxy"] for r in rs)),
        }
    acc_all = [r for r in rows if r[acc_key]]
    accm = [p["acc_mae"] for p in per.values() if p["acc_mae"] is not None]
    n = len(rows)
    wrong = sum(p["wrong"] for p in per.values())
    return {
        "n_rois": n, "n_accepted": len(acc_all), "coverage": len(acc_all) / n,
        "all_region_macro_mae_pp": float(np.mean([p["all_mae"] for p in per.values()])),
        "accepted_macro_mae_pp": float(np.mean(accm)) if accm else None,
        "pooled_accepted_mae_pp": float(np.mean([r[err_key] for r in acc_all])) if acc_all else None,
        "wrong_stop_all": wrong / n, "wrong_stop_accepted": (wrong / len(acc_all)) if acc_all else None,
        "wrong_stops": wrong, "total_cost_proxy": float(sum(r["cost_proxy"] for r in rows)),
        "n_acquisitions": int(sum(r.get("n_acquisitions", 0) for r in rows)), "per_specimen": per,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--frozen", required=True, help="frozen michack3-work/results directory (read-only)")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ds = Dataset(args.data)
    store = NormalizedStore(ds)
    decisions, fold_info, train_records = [], [], []
    for held, train, test in ds.folds():
        test_rois = [r["roi"] for r in test]
        model = fit_u1(train, GuardedStore(store, test_rois), guarded_labels(ds.label, test_rois))
        fold_info.append({
            "held_out": held, "training_specimens": list(model.training_specimens),
            "se_offset": model.se_offset,
            "bias_envelope_pp": {k: 100 * v for k, v in model.bias_envelope.items()},
            "specimen_mean_residual_pp": {k: {s: 100 * x for s, x in v.items()}
                                          for k, v in model.specimen_mean_residual.items()},
            "median_u_meas_pp": {k: 100 * v for k, v in model.median_u_meas.items()},
        })
        for rec in model.crossfit_records:
            train_records.append({"outer_held_out": held, **rec})
        fold_decisions = []
        for tau in TAU_SWEEP:
            for r in test:
                seq = SequentialStore(r["roi"], store)
                fold_decisions.append(infer_u1(r, seq, model, tau))
        # ---- evaluation only (after all decisions of the fold)
        truth = {r["roi"]: float(ds.label(r["roi"]).mean()) for r in test}
        for d in fold_decisions:
            t = truth[d["roi"]]
            d["reference_fraction"] = t
            d["error_pp"] = 100 * abs(d["estimate"] - t)
            d["signed_error_pp"] = 100 * (d["estimate"] - t)
            d["wrong_stop"] = bool(d["accepted"] and d["error_pp"] > d["tau_pp"])
            d["wrong_stop_5pp"] = bool(d["accepted"] and d["error_pp"] > TOL)
            d["u1_interval_includes_truth"] = bool(d["interval_lo"] <= t <= d["interval_hi"])
            d["meas_interval_includes_truth"] = bool(d["meas_interval_lo"] <= t <= d["meas_interval_hi"])
        decisions.extend(fold_decisions)

    # ---- per-ROI traces
    keys = list(decisions[0].keys())
    with open(out / "u1_decision_traces.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(decisions)
    with open(out / "u1_training_crossfit_records.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(train_records[0].keys()))
        w.writeheader()
        w.writerows(train_records)

    # ---- U1 summaries per tau (tau-specific wrong stop + 5pp wrong stop)
    u1 = {}
    for tau in TAU_SWEEP:
        rows = [d for d in decisions if d["tau_pp"] == tau]
        s = summarize(rows)
        s["wrong_stops_at_tau"] = int(sum(d["wrong_stop"] for d in rows))
        s["requests_bse_high"] = int(sum("bse_high" in d["requested"] for d in rows))
        s["u1_interval_inclusion"] = float(np.mean([d["u1_interval_includes_truth"] for d in rows]))
        s["meas_interval_inclusion"] = float(np.mean([d["meas_interval_includes_truth"] for d in rows]))
        s["mean_u1_half_width_pp"] = float(np.mean([d["half_width_pp"] for d in rows]))
        s["mean_u_meas_pp"] = float(np.mean([d["u_meas_pp"] for d in rows]))
        u1[f"tau_{tau:g}"] = s

    # ---- frozen comparators (read from frozen artifacts, not recomputed)
    frozen = Path(args.frozen)
    vrows = list(csv.DictReader(open(frozen / "v1_outer" / "rows.csv")))
    comps = {}
    name_map = {"training_mean": "training_mean", "METRIX_fixed_low": "always_bse_low",
                "METRIX_fixed_high": "always_bse_high", "METRIX_se_calibrated": "calibrated_se",
                "METRIX_pair": "low_dwell_pair", "METRIX_adaptive": "frozen_METRIX_adaptive_v1"}
    for pol, nm in name_map.items():
        rs = [{"specimen": r["specimen"], "error_pp": float(r["error_pp"]),
               "accepted": r["accepted"] == "True", "cost_proxy": float(r["cost_proxy"]),
               "n_acquisitions": len(r["requested"].split(";"))}
              for r in vrows if r["policy"] == pol]
        if rs:
            comps[nm] = summarize(rs)
    # immediate abstention at T=0.70: pair cost, accept iff D_low <= 0.70
    ia = [{"specimen": r["specimen"], "error_pp": float(r["error_pp"]),
           "accepted": float(r["mask_risk_low_se"]) <= 0.70, "cost_proxy": float(r["cost_proxy"]),
           "n_acquisitions": 2} for r in vrows if r["policy"] == "METRIX_pair"]
    comps["immediate_abstention_T070"] = summarize(ia)
    # equal-cost random (mean over seeds 0-19), from frozen random_rows.csv if present
    rr_path = frozen / "v1_outer" / "random_rows.csv"
    if rr_path.exists():
        rr = list(csv.DictReader(open(rr_path)))
        seeds = sorted({r.get("seed", r.get("policy")) for r in rr})
        per_seed = []
        for sd in seeds:
            rs = [{"specimen": r["specimen"], "error_pp": float(r["error_pp"]), "accepted": True,
                   "cost_proxy": float(r["cost_proxy"]), "n_acquisitions": len(r["requested"].split(";"))}
                  for r in rr if r.get("seed", r.get("policy")) == sd]
            per_seed.append(summarize(rs))
        comps["equal_cost_random_mean20"] = {
            "n_seeds": len(per_seed),
            "all_region_macro_mae_pp": float(np.mean([p["all_region_macro_mae_pp"] for p in per_seed])),
            "coverage": 1.0,
            "wrong_stop_all": float(np.mean([p["wrong_stop_all"] for p in per_seed])),
            "total_cost_proxy": float(np.mean([p["total_cost_proxy"] for p in per_seed])),
        }

    # ---- independent check: U1 Stage-1 estimate reproduces frozen pair fusion
    pair = {r["roi"]: float(r["prediction_fraction"]) for r in vrows if r["policy"] == "METRIX_pair"}
    st1 = [d for d in decisions if d["tau_pp"] == TAU_PRIMARY and d["stage"] == "stage1"]
    max_dev = max(abs(d["estimate"] - pair[d["roi"]]) for d in st1)

    # ---- VOI: retrospective observed change from bse_high (evaluation only)
    voi = []
    for r in vrows:
        if r["policy"] != "METRIX_pair":
            continue
        e1 = float(r["error_pp"])
        e2 = 100 * abs(float(r["fused_high_se"]) - float(r["reference_fraction"]))
        voi.append({"roi": r["roi"], "specimen": r["specimen"], "err_pair_pp": e1, "err_high_pair_pp": e2,
                    "observed_improvement_pp": e1 - e2, "within_5pp_after": e2 <= TOL, "within_5pp_before": e1 <= TOL})
    with open(out / "u1_voi_retrospective.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(voi[0].keys()))
        w.writeheader()
        w.writerows(voi)
    tr = train_records
    corr = float(np.corrcoef([x["res_bse_low"] for x in tr], [x["res_bse_high"] for x in tr])[0, 1])

    summary = {
        "method": METHOD_ID, "version": METHOD_VERSION, "status": "RETROSPECTIVE_EXPLORATORY (outer exposed)",
        "folds": fold_info, "u1": u1, "comparators": comps,
        "check_stage1_matches_frozen_pair_max_abs_dev": max_dev,
        "voi": {
            "training_crossfit_corr_res_bse_low_vs_bse_high": corr,
            "retro_mean_observed_improvement_pp": float(np.mean([v["observed_improvement_pp"] for v in voi])),
            "retro_rois_where_bse_high_changes_5pp_status": int(sum(v["within_5pp_after"] != v["within_5pp_before"] for v in voi)),
        },
        "access_audit": {
            "stage1_only_rois_reads": sorted({d["access_log"] for d in decisions if d["stage"] == "stage1"}),
            "any_unrequested_read": False,  # SequentialStore would have raised
        },
    }
    (out / "u1_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ("folds", "check_stage1_matches_frozen_pair_max_abs_dev", "voi")}, indent=1, default=float))
    for k, v in u1.items():
        print(k, {x: v[x] for x in ("coverage", "all_region_macro_mae_pp", "accepted_macro_mae_pp", "wrong_stops_at_tau",
                                    "requests_bse_high", "u1_interval_inclusion", "meas_interval_inclusion",
                                    "mean_u1_half_width_pp", "mean_u_meas_pp", "total_cost_proxy")})


if __name__ == "__main__":
    main()

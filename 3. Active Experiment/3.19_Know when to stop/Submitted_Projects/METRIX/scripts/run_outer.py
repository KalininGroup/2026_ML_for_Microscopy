"""METRIX v1 frozen outer evaluation (3.19 Know When to Stop).

Run once after docs/v1-freeze.md.  Labels of the held-out specimen are guarded
from every fitting/evidence call and are read only by the evaluator after the
decision has been made.  No API/LLM is used.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from reliable_sem.benchmark import summarize
from reliable_sem.core import Dataset
from reliable_sem.v1 import NormalizedStore
from reliable_sem.v1_final import (
    FinalConfig,
    config_dict,
    decide_final,
    evaluate_final_decision,
    fit_final_v1,
    fixed_high_decision,
    fixed_low_decision,
    pair_fusion_decision,
)

THRESHOLD_GRID = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))  # 0.50..0.95
SEEDS = tuple(range(20))


def high_pair_decision(evidence):
    return {
        "prediction_fraction": evidence.fused_high_se,
        "mask_view": "high",
        "accepted": True,
        "reason": "high_pair_always_accept",
        "requested": "bse_low;se_low;bse_high",
        "cost_proxy": float(evidence.low_cost + evidence.se_cost + evidence.high_cost),
        "risk_at_stop_pp": 100.0 * evidence.mask_risk_high_se,
        "reliability_score": 1.0 - evidence.mask_risk_high_se,
        "stop_stage": "high+se",
    }


def se_calibrated_decision(evidence):
    return {
        "prediction_fraction": evidence.se_pred,
        "mask_view": "se",
        "accepted": True,
        "reason": "se_calibrated_only",
        "requested": "bse_low;se_low",
        "cost_proxy": float(evidence.low_cost + evidence.se_cost),
        "risk_at_stop_pp": 100.0 * evidence.mask_risk_low_se,
        "reliability_score": 1.0 - evidence.mask_risk_low_se,
        "stop_stage": "low+se",
    }


def random_pair_decision(evidence, escalated, reason):
    return {
        "prediction_fraction": evidence.fused_high_se if escalated else evidence.fused_low_se,
        "mask_view": "high" if escalated else "low",
        "accepted": True,
        "reason": reason,
        "requested": "bse_low;se_low;bse_high"
        if escalated
        else "bse_low;se_low",
        "cost_proxy": float(
            evidence.low_cost
            + evidence.se_cost
            + (evidence.high_cost if escalated else 0.0)
        ),
        "risk_at_stop_pp": 100.0
        * (
            evidence.mask_risk_high_se
            if escalated
            else evidence.mask_risk_low_se
        ),
        "reliability_score": 1.0
        - (
            evidence.mask_risk_high_se
            if escalated
            else evidence.mask_risk_low_se
        ),
        "stop_stage": "high+se" if escalated else "low+se",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--output", default="results/v1_outer")
    parser.add_argument("--tolerance-pp", type=float, default=5.0)
    parser.add_argument(
        "--threshold", type=float, default=0.70,
        help="Frozen primary mask-disagreement threshold (see docs/v1-freeze.md)",
    )
    args = parser.parse_args()

    dataset = Dataset(args.data)
    store = NormalizedStore(dataset)
    config = FinalConfig(mask_threshold=args.threshold)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    main_rows = []
    random_rows = []
    sensitivity_rows = []
    budget_rows = []
    folds_meta = []

    for fold_index, (held_out, outer_train, outer_test) in enumerate(dataset.folds()):
        allowed_rois = {r["roi"] for r in outer_train}
        real_label = dataset.label

        def guarded_label(roi, allowed=allowed_rois, loader=real_label):
            if roi not in allowed:
                raise AssertionError(f"Outer-test label access attempted: {roi}")
            return loader(roi)

        model = fit_final_v1(outer_train, store, guarded_label, config)
        assert held_out not in model.training_specimens
        train_mean = float(
            np.mean([np.asarray(guarded_label(r["roi"]), dtype=bool).mean() for r in outer_train])
        )

        fold_records = []
        for region in outer_test:
            roi = region["roi"]
            evidence = model.evidence(region, store)  # image-only
            decisions = {
                "METRIX_adaptive": decide_final(evidence, config),
                "METRIX_pair": pair_fusion_decision(evidence),
                "METRIX_high_pair": high_pair_decision(evidence),
                "METRIX_fixed_low": fixed_low_decision(evidence),
                "METRIX_fixed_high": fixed_high_decision(evidence),
                "METRIX_se_calibrated": se_calibrated_decision(evidence),
            }
            fold_records.append((region, evidence, decisions))

        # Evaluator-only access to held-out labels starts here, after every decision.
        for region, evidence, decisions in fold_records:
            roi = region["roi"]
            truth = real_label(roi)
            for policy_name, decision in decisions.items():
                row = evaluate_final_decision(
                    policy_name, evidence, decision, truth, args.tolerance_pp
                )
                row.update(
                    {
                        "outer_fold_held_out": held_out,
                        "held_out_specimen": held_out,
                        "decision_threshold": config.mask_threshold,
                    }
                )
                main_rows.append(row)

            # training_mean control: same cost convention as the starter baseline
            reference = float(np.asarray(truth, dtype=bool).mean())
            tm_row = {
                "policy": "training_mean",
                "specimen": evidence.specimen,
                "roi": roi,
                "prediction_fraction": train_mean,
                "reference_fraction": reference,
                "error_pp": 100.0 * abs(train_mean - reference),
                "iou": None,
                "accepted": True,
                "reason": "training_mean_control",
                "requested": "bse_low",
                "cost_proxy": float(evidence.low_cost),
                "risk_at_stop_pp": float("nan"),
                "reliability_score": float("nan"),
                "stop_stage": "low",
                "wrong_stop": bool(100.0 * abs(train_mean - reference) > args.tolerance_pp),
                "low_pred": evidence.low_pred,
                "se_raw": evidence.se_raw,
                "se_pred": evidence.se_pred,
                "high_pred": evidence.high_pred,
                "fused_low_se": evidence.fused_low_se,
                "fused_high_se": evidence.fused_high_se,
                "mask_iou_low_se": evidence.mask_iou_low_se,
                "mask_risk_low_se": evidence.mask_risk_low_se,
                "mask_iou_high_se": evidence.mask_iou_high_se,
                "mask_risk_high_se": evidence.mask_risk_high_se,
                "outer_fold_held_out": held_out,
                "held_out_specimen": held_out,
                "decision_threshold": config.mask_threshold,
            }
            main_rows.append(tm_row)

            # Threshold sensitivity for the adaptive policy (all thresholds reported).
            for threshold in THRESHOLD_GRID:
                cfg = replace(config, mask_threshold=threshold)
                decision = decide_final(evidence, cfg)
                row = evaluate_final_decision(
                    f"METRIX_adaptive_T{threshold:.2f}",
                    evidence,
                    decision,
                    truth,
                    args.tolerance_pp,
                )
                row.update(
                    {
                        "outer_fold_held_out": held_out,
                        "held_out_specimen": held_out,
                        "decision_threshold": threshold,
                    }
                )
                sensitivity_rows.append(row)
                budget_rows.append(
                    {
                        "kind": "adaptive_threshold",
                        "setting": f"{threshold:.2f}",
                        "seed": "deterministic",
                        "outer_fold_held_out": held_out,
                        "specimen": evidence.specimen,
                        "roi": roi,
                        "accepted": row["accepted"],
                        "error_pp": row["error_pp"],
                        "iou": row["iou"],
                        "wrong_stop": row["wrong_stop"],
                        "cost_proxy": row["cost_proxy"],
                        "escalated": int("bse_high" in row["requested"]),
                    }
                )

            # Equal-cost random comparator: same per-fold escalation count as the
            # frozen primary adaptive policy, seeds 0-19.  Predictions are the same
            # paired fusion; only which ROIs are escalated is randomized.
            escalated_count = sum(
                1
                for _, _, decs in fold_records
                if "bse_high" in decs["METRIX_adaptive"]["requested"]
            )
            for seed in SEEDS:
                rng = np.random.default_rng([seed, fold_index])
                chosen = set(
                    int(i) for i in rng.choice(len(fold_records), size=escalated_count, replace=False)
                ) if escalated_count else set()
                my_index = [i for i, rec in enumerate(fold_records) if rec[0]["roi"] == roi][0]
                escalated = my_index in chosen
                decision = random_pair_decision(
                    evidence,
                    escalated,
                    "random_equal_cost_escalated"
                    if escalated
                    else "random_equal_cost_not_escalated",
                )
                row = evaluate_final_decision(
                    f"random_equal_cost_seed{seed:02d}",
                    evidence,
                    decision,
                    truth,
                    args.tolerance_pp,
                )
                row.update(
                    {
                        "outer_fold_held_out": held_out,
                        "held_out_specimen": held_out,
                        "decision_threshold": config.mask_threshold,
                        "seed": seed,
                    }
                )
                random_rows.append(row)

                # Budget sweep: random escalation of k=0..4 ROIs per fold.
                for k in range(len(fold_records) + 1):
                    rng_k = np.random.default_rng([seed, fold_index, k])
                    chosen_k = set(
                        int(i) for i in rng_k.choice(len(fold_records), size=k, replace=False)
                    ) if k else set()
                    esc_k = my_index in chosen_k
                    dec_k = random_pair_decision(
                        evidence,
                        esc_k,
                        "random_budget_escalated" if esc_k else "random_budget_not_escalated",
                    )
                    row_k = evaluate_final_decision(
                        "random_budget", evidence, dec_k, truth, args.tolerance_pp
                    )
                    budget_rows.append(
                        {
                            "kind": "random_budget",
                            "setting": str(k),
                            "seed": str(seed),
                            "outer_fold_held_out": held_out,
                            "specimen": evidence.specimen,
                            "roi": roi,
                            "accepted": row_k["accepted"],
                            "error_pp": row_k["error_pp"],
                            "iou": row_k["iou"],
                            "wrong_stop": row_k["wrong_stop"],
                            "cost_proxy": row_k["cost_proxy"],
                            "escalated": int(esc_k),
                        }
                    )

        folds_meta.append(
            {
                "outer_fold_held_out": held_out,
                "training_specimens": sorted({r["specimen"] for r in outer_train}),
                "training_rois": len(outer_train),
                "test_rois": len(outer_test),
                "se_offset": model.se_offset,
                "base_parameters": {
                    view: [threshold, bool(bright)]
                    for view, (threshold, bright) in model.base.parameters.items()
                },
            }
        )

    # ---------- write row files ----------
    def write_rows(path, rows):
        keys = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

    write_rows(output / "rows.csv", main_rows)
    write_rows(output / "random_rows.csv", random_rows)
    write_rows(output / "threshold_sensitivity_rows.csv", sensitivity_rows)

    # ---------- policy summaries ----------
    def summarize_policy(rows_for_summary):
        summary = summarize(rows_for_summary, args.tolerance_pp)
        return summary

    all_rows = main_rows + random_rows + sensitivity_rows
    policies = summarize_policy(all_rows)
    for policy, result in policies.items():
        policy_rows = [r for r in all_rows if r["policy"] == policy]
        result["total_cost_proxy_all_rois"] = float(
            sum(r["cost_proxy"] for r in policy_rows)
        )
        result["n_accepted"] = int(sum(1 for r in policy_rows if r["accepted"]))

    # Aggregate random seed distributions for the equal-cost comparator.
    random_seed_policies = sorted({r["policy"] for r in random_rows})
    seed_summary = {}
    for metric in (
        "coverage",
        "mae_pp",
        "iou",
        "wrong_stop_fraction_of_all",
        "wrong_stop_fraction_of_accepted",
        "cost_proxy",
    ):
        values = [
            policies[p][metric]
            for p in random_seed_policies
            if policies[p][metric] is not None
        ]
        seed_summary[metric] = {
            "mean": float(np.mean(values)) if values else None,
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "min": float(np.min(values)) if values else None,
            "max": float(np.max(values)) if values else None,
            "n_seeds": len(values),
        }
    seed_summary["total_cost_proxy_all_rois"] = {
        "mean": float(np.mean([policies[p]["total_cost_proxy_all_rois"] for p in random_seed_policies])),
        "sd": float(np.std([policies[p]["total_cost_proxy_all_rois"] for p in random_seed_policies], ddof=1)),
        "min": float(np.min([policies[p]["total_cost_proxy_all_rois"] for p in random_seed_policies])),
        "max": float(np.max([policies[p]["total_cost_proxy_all_rois"] for p in random_seed_policies])),
    }

    # ---------- policies_summary.csv ----------
    main_policy_names = [
        "training_mean",
        "METRIX_fixed_low",
        "METRIX_fixed_high",
        "METRIX_se_calibrated",
        "METRIX_pair",
        "METRIX_high_pair",
        "METRIX_adaptive",
    ] + [f"METRIX_adaptive_T{t:.2f}" for t in THRESHOLD_GRID]
    with (output / "policies_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "policy", "n_rois", "n_accepted", "coverage", "mae_pp", "iou",
            "wrong_stop_fraction_of_all", "wrong_stop_fraction_of_accepted",
            "cost_proxy", "total_cost_proxy_all_rois",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name in main_policy_names + random_seed_policies:
            result = policies[name]
            writer.writerow({"policy": name, **{k: result[k] for k in fields if k != "policy"}})

    # ---------- budget_sweep.csv ----------
    def agg_budget(rows, kind, setting, seed_label):
        n = len(rows)
        acc = [r for r in rows if r["accepted"]]
        # aggregate inside specimen then macro-average, matching evaluation protocol
        per_spec = {}
        for specimen in sorted({r["specimen"] for r in rows}):
            group = [r for r in rows if r["specimen"] == specimen]
            gacc = [r for r in group if r["accepted"]]
            per_spec[specimen] = {
                "coverage": len(gacc) / len(group),
                "mae": float(np.mean([r["error_pp"] for r in gacc])) if gacc else None,
                "iou": float(np.mean([r["iou"] for r in gacc])) if gacc else None,
                "wrong_all": sum(1 for r in gacc if r["wrong_stop"]) / len(group),
                "wrong_acc": (sum(1 for r in gacc if r["wrong_stop"]) / len(gacc)) if gacc else None,
                "cost": float(np.sum([r["cost_proxy"] for r in group])),
            }
        def macro(key):
            vals = [v[key] for v in per_spec.values() if v[key] is not None]
            return float(np.mean(vals)) if vals else None
        return {
            "kind": kind,
            "setting": setting,
            "seed": seed_label,
            "n": n,
            "coverage": float(np.mean([r["accepted"] for r in rows])),
            "mae_pp": float(np.mean([r["error_pp"] for r in acc])) if acc else None,
            "macro_mae_pp": macro("mae"),
            "macro_iou": macro("iou"),
            "wrong_stop_all": float(np.mean([1.0 if (r["accepted"] and r["wrong_stop"]) else 0.0 for r in rows])),
            "wrong_stop_accepted": (sum(1 for r in acc if r["wrong_stop"]) / len(acc)) if acc else None,
            "macro_wrong_stop_accepted": macro("wrong_acc"),
            "total_cost_proxy_all_rois": float(np.sum([r["cost_proxy"] for r in rows])),
            "escalated_rois": int(sum(r["escalated"] for r in rows)),
        }

    sweep_rows = []
    # deterministic adaptive threshold curve
    for t in THRESHOLD_GRID:
        rows = [r for r in budget_rows if r["kind"] == "adaptive_threshold" and r["setting"] == f"{t:.2f}"]
        sweep_rows.append(agg_budget(rows, "adaptive_threshold", f"{t:.2f}", "deterministic"))
    # random budget: per k x seed
    for k in range(5):
        for seed in SEEDS:
            rows = [
                r for r in budget_rows
                if r["kind"] == "random_budget" and r["setting"] == str(k) and r["seed"] == str(seed)
            ]
            if rows:
                sweep_rows.append(agg_budget(rows, "random_budget", str(k), str(seed)))
    with (output / "budget_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)

    summary = {
        "project": "METRIX — Reliability-Aware Microstructure Analysis (dFRYX LAB)",
        "challenge": "3.19 Know when to stop",
        "config": config_dict(config),
        "threshold_grid": list(THRESHOLD_GRID),
        "random_seeds": list(SEEDS),
        "tolerance_pp": args.tolerance_pp,
        "cost_units": "dwell_seconds * 1e6 * pixel_count summed over distinct requested views; proxy, not time or dose",
        "folds": folds_meta,
        "policies": policies,
        "random_equal_cost_seed_summary": seed_summary,
        "budget_sweep": sweep_rows,
        "outer_test_exposure_disclosure": (
            "scripts/diagnose_views.py previously printed evaluator-only outer-test "
            "predictions/labels for all 12 ROIs. Outer test is not pristine; no outer "
            "outcome was used to fit parameters or choose the threshold (selected on "
            "training-only inner validation). Treat outer numbers as retrospective."
        ),
        "cautions": [
            "Only three specimens; report per-specimen results; no pixel-level significance.",
            "Starter masks are approximate annotations.",
            "Inner validation showed the mask-disagreement gate is weak; see docs/v1-freeze.md.",
            "No LLM/Claude was used; primary results are deterministic and API-key-free.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print("METRIX v1 outer evaluation (single run after freeze)")
    for name in ["training_mean", "METRIX_fixed_low", "METRIX_fixed_high", "METRIX_se_calibrated", "METRIX_pair", "METRIX_high_pair", "METRIX_adaptive"]:
        r = policies[name]
        print(
            f"{name:22s} cov={r['coverage']:.2f} accMAE={r['mae_pp']} "
            f"IoU={r['iou']} wrongAll={r['wrong_stop_fraction_of_all']:.2f} "
            f"wrongAcc={r['wrong_stop_fraction_of_accepted']} "
            f"totalCost={r['total_cost_proxy_all_rois']:.0f}"
        )
    print("equal-cost random seeds:", json.dumps(seed_summary, indent=1))


if __name__ == "__main__":
    main()

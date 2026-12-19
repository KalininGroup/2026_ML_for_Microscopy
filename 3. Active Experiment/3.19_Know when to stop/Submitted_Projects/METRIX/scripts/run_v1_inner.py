"""Inner-validation comparison for 3.19 v1 (training specimens only).

For each outer specimen-held-out fold, this script evaluates candidate variants by
leave-one-specimen-out cross-fitting *inside the two training specimens*.  It
never accesses outer-test images or labels; a guarded label loader enforces this.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from reliable_sem.core import Dataset
from reliable_sem.v1 import (
    NormalizedStore,
    PolicyParams,
    V1Config,
    auroc,
    decide_sequential,
    evaluate_decision,
    fit_v1,
    fixed_high_decision,
    fixed_low_decision,
    summarize_rows,
)


def candidate_configs():
    configs = []
    for method in ("otsu", "fitted"):
        for calibration in ("none", "offset", "linear", "shrink_offset"):
            configs.append(V1Config(method=method, calibration=calibration, feature_set="sem"))
    configs.append(V1Config(method="otsu", calibration="offset", feature_set="starter"))
    configs.append(V1Config(method="fitted", calibration="offset", feature_set="starter"))
    return configs


def config_id(config):
    return f"{config.method}__{config.calibration}__{config.feature_set}"


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--output", default="results/v1_inner")
    parser.add_argument("--tau-low", type=float, default=5.0)
    parser.add_argument("--tau-se", type=float, default=5.0)
    parser.add_argument("--agree-pp", type=float, default=10.0)
    parser.add_argument("--tau-high", type=float, default=5.0)
    parser.add_argument("--tolerance-pp", type=float, default=5.0)
    args = parser.parse_args()

    dataset = Dataset(args.data)
    store = NormalizedStore(dataset)
    configs = candidate_configs()
    policy_params = PolicyParams(
        tau_low=args.tau_low,
        tau_se=args.tau_se,
        agree_pp=args.agree_pp,
        tau_high=args.tau_high,
        use_se=True,
        abstain=True,
    )
    no_se_params = PolicyParams(
        tau_low=args.tau_low,
        tau_se=args.tau_se,
        agree_pp=args.agree_pp,
        tau_high=args.tau_high,
        use_se=False,
        abstain=True,
    )
    no_abstain_params = PolicyParams(
        tau_low=args.tau_low,
        tau_se=args.tau_se,
        agree_pp=args.agree_pp,
        tau_high=args.tau_high,
        use_se=True,
        abstain=False,
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    view_rows = []
    outer_results = {}

    for outer_held_out, outer_train, outer_test in dataset.folds():
        # Guard: only labels belonging to outer_train may be read in this fold.
        allowed_rois = {r["roi"] for r in outer_train}
        real_label = dataset.label

        def guarded_label(roi, allowed=allowed_rois, loader=real_label):
            if roi not in allowed:
                raise AssertionError(f"Outer-test label access attempted: {roi}")
            return loader(roi)

        outer_entry = {
            "outer_held_out_not_evaluated": outer_held_out,
            "inner_validation_specimens": [],
            "guard_passed": True,
            "configs": {},
        }
        train_specimens = sorted({r["specimen"] for r in outer_train})
        per_config_rows = {config_id(c): [] for c in configs}
        per_config_view_rows = {config_id(c): [] for c in configs}

        for inner_specimen in train_specimens:
            inner_train = [r for r in outer_train if r["specimen"] != inner_specimen]
            inner_val = [r for r in outer_train if r["specimen"] == inner_specimen]
            outer_entry["inner_validation_specimens"].append(inner_specimen)
            assert len({r["specimen"] for r in inner_train}) == 1
            assert {r["specimen"] for r in inner_val} == {inner_specimen}

            for config in configs:
                cid = config_id(config)
                model = fit_v1(
                    inner_train, store, guarded_label, config, crossfit=False
                )
                assert inner_specimen not in model.training_specimens
                for region in inner_val:
                    roi = region["roi"]
                    evidence = model.evidence(region, store)
                    truth = real_label(roi)
                    for policy_name, decision in [
                        ("fixed_low", fixed_low_decision(evidence)),
                        ("fixed_high", fixed_high_decision(evidence)),
                        ("sequential_full", decide_sequential(evidence, policy_params)),
                        ("sequential_no_se", decide_sequential(evidence, no_se_params)),
                        (
                            "sequential_no_abstain",
                            decide_sequential(evidence, no_abstain_params),
                        ),
                    ]:
                        row = evaluate_decision(
                            policy_name,
                            evidence,
                            decision,
                            truth,
                            tolerance_pp=args.tolerance_pp,
                        )
                        row.update(
                            {
                                "config_id": cid,
                                "method": config.method,
                                "calibration": config.calibration,
                                "feature_set": config.feature_set,
                                "outer_fold_held_out": outer_held_out,
                                "inner_validation_specimen": inner_specimen,
                            }
                        )
                        per_config_rows[cid].append(row)

                    for view, prediction, risk, mask in [
                        ("bse_low", evidence.low_pred, evidence.risk_low, evidence.low_mask),
                        ("se_low", evidence.se_pred, evidence.risk_se, evidence.se_mask),
                        ("bse_high", evidence.high_pred, evidence.risk_high, evidence.high_mask),
                    ]:
                        reference = float(truth.mean())
                        view_rows.append(
                            {
                                "config_id": cid,
                                "method": config.method,
                                "calibration": config.calibration,
                                "feature_set": config.feature_set,
                                "outer_fold_held_out": outer_held_out,
                                "inner_validation_specimen": inner_specimen,
                                "roi": roi,
                                "view": view,
                                "prediction_fraction": float(prediction),
                                "reference_fraction": reference,
                                "error_pp": 100.0 * abs(float(prediction) - reference),
                                "iou": float(
                                    np.count_nonzero(mask & truth)
                                    / max(np.count_nonzero(mask | truth), 1)
                                ),
                                "risk_pp": float(risk),
                            }
                        )
                        per_config_view_rows[cid].append(view_rows[-1])

        for config in configs:
            cid = config_id(config)
            config_rows = per_config_rows[cid]
            rows.extend(config_rows)
            rows_for_summary = [
                {k: v for k, v in row.items() if k in (
                    "policy", "specimen", "roi", "error_pp", "iou", "accepted", "cost_proxy"
                )}
                for row in config_rows
            ]
            policies = summarize_rows(rows_for_summary, args.tolerance_pp)
            views = {view: [] for view in ("bse_low", "se_low", "bse_high")}
            for row in per_config_view_rows[cid]:
                views[row["view"]].append(row)
            view_metrics = {}
            for view, items in views.items():
                errors = [item["error_pp"] for item in items]
                wrong = [item["error_pp"] > args.tolerance_pp for item in items]
                risks = [item["risk_pp"] for item in items]
                rho = None
                if len(set(risks)) > 1 and len(set(errors)) > 1:
                    rho = float(spearmanr(risks, errors).statistic)
                view_metrics[view] = {
                    "n": len(items),
                    "mae_pp": mean_or_none(errors),
                    "mean_risk_pp": mean_or_none(risks),
                    "auroc_error_over_tolerance": auroc(risks, wrong),
                    "spearman_risk_error": rho,
                    "mean_iou": mean_or_none([item["iou"] for item in items]),
                }
            outer_entry["configs"][cid] = {
                "config": asdict(config),
                "policies": policies,
                "view_metrics": view_metrics,
            }

        # Stage-2 AUROC computed from low-view errors in view rows.
        for config in configs:
            cid = config_id(config)
            seq_rows = [
                row for row in per_config_rows[cid] if row["policy"] == "sequential_full"
            ]
            low_errors = {
                (row["inner_validation_specimen"], row["roi"]): row["error_pp"]
                for row in per_config_view_rows[cid]
                if row["view"] == "bse_low"
            }
            stage2_scores = [row["stage2_risk_pp"] for row in seq_rows]
            stage2_targets = [
                low_errors[(row["inner_validation_specimen"], row["roi"])]
                for row in seq_rows
            ]
            warnings_ = [value > args.tolerance_pp for value in stage2_targets]
            rho = None
            if len(set(stage2_scores)) > 1 and len(set(stage2_targets)) > 1:
                rho = float(spearmanr(stage2_scores, stage2_targets).statistic)
            outer_entry["configs"][cid]["stage2_metrics"] = {
                "n": len(seq_rows),
                "auroc_low_error_over_tolerance": auroc(stage2_scores, warnings_),
                "spearman_risk_low_error": rho,
                "mean_stage2_risk_pp": mean_or_none(stage2_scores),
                "mean_low_error_pp": mean_or_none(stage2_targets),
            }
        outer_results[outer_held_out] = outer_entry
        print(f"Inner validation done for outer fold held-out={outer_held_out}", flush=True)

    summary = {
        "protocol": {
            "scope": "training specimens only; outer-test images and labels untouched",
            "outer_folds": sorted(outer_results),
            "guard": "each fold permits labels only for ROIs in outer_train",
            "tolerance_pp": args.tolerance_pp,
            "policy": asdict(policy_params),
            "random_seeds": "not used in inner validation",
            "cost_units": "dwell_microseconds_times_registered_crop_pixels; not actual time or dose",
        },
        "candidates": [asdict(config) for config in configs],
        "outer_folds": outer_results,
        "cautions": [
            "Inner models are fitted on one training specimen (four ROIs); tiny-sample instability is expected.",
            "Inner validation is used to compare variants within training data, not as final performance.",
            "Policy thresholds are fixed a priori; no outer-test outcome is used here.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    if rows:
        fieldnames = list(rows[0].keys())
        extra = [key for row in rows for key in row if key not in fieldnames]
        for key in extra:
            if key not in fieldnames:
                fieldnames.append(key)
        with (output / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    if view_rows:
        with (output / "view_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(view_rows[0].keys()))
            writer.writeheader()
            writer.writerows(view_rows)

    print("\nInner validation, sequential_full policy (specimen macro averages):")
    print(
        f"{'outer_held_out':18s} {'config':36s} {'MAE_all':>8s} {'MAE_acc':>8s} "
        f"{'cov':>5s} {'wrong_all':>9s} {'cost':>12s}"
    )
    for outer_held_out, entry in outer_results.items():
        for cid, result in entry["configs"].items():
            policy = result["policies"]["sequential_full"]
            mae_acc = policy["mae_accepted_pp"]
            print(
                f"{outer_held_out:18s} {cid:36s} {policy['mae_all_pp']:8.2f} "
                f"{(mae_acc if mae_acc is not None else float('nan')):8.2f} "
                f"{policy['coverage']:5.2f} {policy['wrong_stop_fraction_of_all']:9.2f} "
                f"{policy['total_cost_proxy']:12.0f}",
                flush=True,
            )


if __name__ == "__main__":
    main()

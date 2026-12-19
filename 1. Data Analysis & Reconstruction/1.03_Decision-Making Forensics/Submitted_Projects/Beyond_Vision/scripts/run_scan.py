"""Single-rule scan on DEV: does "pick the largest / smallest f" explain a trace?

For every set-A trace and every content feature (plus list position as a nuisance
check) reports the mean within-set rank of the chosen patch and the number of hits
of the argmax / argmin rule. Significance of the *best* rule per trace is judged
against the same scan run on uniformly random choices (max-statistic null).

    python scripts/run_scan.py [--config configs/dev_experiments.json]
"""
import argparse

import numpy as np

from dmf import evaluate, experiment, features


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dev_experiments.json")
    ap.add_argument("--out", default="reports/scan_dev.json")
    args = ap.parse_args()
    cfg = experiment.load_config(args.config)

    feats = {k: v for k, v in experiment.dev_content("A").items() if k in cfg["content_features"]}
    feats["index_lin"] = features.index_features(70)["index_lin"]
    null = evaluate.rule_scan_null(feats, cfg["scan_null_draws"], cfg["seed"])
    thresholds = {
        "best_hits_p95": int(np.percentile(null["best_hits"], 95)),
        "best_rank_dev_p95": float(np.percentile(null["best_rank_dev"], 95)),
    }
    print(f"null (uniform random choices, {len(feats)} features x 2 directions): "
          f"95th pct of best rule = {thresholds['best_hits_p95']} hits of 70, "
          f"|mean rank - 0.5| = {thresholds['best_rank_dev_p95']:.3f}")

    results = {}
    for trace in experiment.SET_A_TRACES:
        y = experiment.dev_choices([trace])[0]
        rows = evaluate.rule_scan(feats, y)
        best = max(rows, key=lambda r: max(r["hits_max"], r["hits_min"]))
        best_hits = max(best["hits_max"], best["hits_min"])
        strongest = max(rows, key=lambda r: abs(r["mean_rank"] - 0.5))
        p_hits = float((1 + (null["best_hits"] >= best_hits).sum()) / (1 + len(null["best_hits"])))
        p_rank = float((1 + (null["best_rank_dev"] >= abs(strongest["mean_rank"] - 0.5)).sum())
                       / (1 + len(null["best_rank_dev"])))
        results[trace] = {"rows": rows, "best_rule": {
            "feature": best["feature"], "direction": "max" if best["hits_max"] >= best["hits_min"] else "min",
            "hits": best_hits, "p_max_stat": p_hits},
            "strongest_rank": {"feature": strongest["feature"], "mean_rank": strongest["mean_rank"],
                               "p_max_stat": p_rank}}
        print(f"{trace:>11}: best rule {results[trace]['best_rule']['direction']} {best['feature']:<12}"
              f" {best_hits:>2}/70 (p={p_hits:.4f}) | strongest rank {strongest['feature']:<12}"
              f" {strongest['mean_rank']:.2f} (p={p_rank:.4f})")
    experiment.save_result(args.out, {"null_thresholds": thresholds, "traces": results}, cfg)


if __name__ == "__main__":
    main()

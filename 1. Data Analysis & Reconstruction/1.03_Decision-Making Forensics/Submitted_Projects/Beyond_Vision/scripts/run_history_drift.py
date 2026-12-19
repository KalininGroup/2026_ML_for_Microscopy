"""H8 (history dependence beyond content) and H9 (no detectable drift), DEV only.

H8: content model vs. content + history terms (distance to the previous and to the
    nearest earlier own selection, teacher-forced: row t uses only choices < t).
    Evaluated by rolling-origin forecasting (train on steps < s, predict the next 10),
    as required by review point R5. sim0-sim2, whose choices are explained by content
    alone, are the negative control: history terms should add nothing for them.
H9: content model vs. content + content x time interactions (step index is known
    before each decision), nested step-grouped CV. Plus rolling-origin top-1 per block.

    python scripts/run_history_drift.py [--config configs/dev_experiments.json]
"""
import argparse

import numpy as np

from dmf import dataset, evaluate, experiment, features

TRACES = ("gpt0", "gpt1", "simulated0", "simulated1", "simulated2")
HISTORY = ("dist_prev", "dist_nearest_past")


def paired(a, b, cfg):
    mean, lo, hi = evaluate.bootstrap_mean_ci(a - b, cfg["bootstrap_ci_draws"], cfg["seed"])
    return {"mean": mean, "ci95": [lo, hi]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dev_experiments.json")
    ap.add_argument("--out", default="reports/history_drift_dev.json")
    args = ap.parse_args()
    cfg = experiment.load_config(args.config)
    cv, grid = cfg["cv"], cfg["grids"]["independent"]

    positions = dataset.load_candidate_sets()["A"].positions[dataset.DEV_STEPS]
    x = features.feature_matrix(experiment.dev_content("A"), cfg["content_features"])
    tau = ((np.arange(70) - 34.5) / 70.0)[:, None, None]
    x_drift = np.concatenate([x, x * tau], -1)

    out = {}
    print("H8 history, rolling origin (train on steps < s, predict next 10; 40 test decisions)")
    print("H9 drift, nested CV: content x time interactions")
    for trace in TRACES:
        y = experiment.dev_choices([trace])[0]
        hist = features.feature_matrix(features.history_features(positions, y), HISTORY)
        x_hist = np.concatenate([x, hist], -1)

        base_ro = evaluate.rolling_origin(x, y, "independent", grid, seed=cfg["seed"])
        hist_ro = evaluate.rolling_origin(x_hist, y, "independent", grid, seed=cfg["seed"])
        y_test = y[base_ro["steps"]][None]
        s_base = evaluate.decision_scores(base_ro["logp"], y_test)
        s_hist = evaluate.decision_scores(hist_ro["logp"], y_test)
        h8 = paired(s_hist["logp"][0], s_base["logp"][0], cfg)
        blocks = {int(s): float(v) for s, v in zip(
            range(30, 70, 10), s_base["top1"][0].reshape(4, 10).mean(1))}

        coef, _, _ = evaluate.fit_full(x_hist, y, "independent", grid, cv["inner_k"], cfg["seed"])
        hist_coef = dict(zip(HISTORY, coef[0, -len(HISTORY):]))

        res_b = evaluate.nested_cv(x, y, "independent", grid, cv["outer_k"], cv["inner_k"], cv["repeats"], cfg["seed"])
        res_d = evaluate.nested_cv(x_drift, y, "independent", grid, cv["outer_k"], cv["inner_k"], cv["repeats"], cfg["seed"])
        y_rep = np.broadcast_to(y, (cv["repeats"], 1, 70))
        lb = evaluate.decision_scores(res_b["logp"], y_rep)["logp"].mean(0)[0]
        ld = evaluate.decision_scores(res_d["logp"], y_rep)["logp"].mean(0)[0]
        h9 = paired(ld, lb, cfg)

        out[trace] = {
            "history": {"content_logp": float(s_base["logp"].mean()), "content_top1": float(s_base["top1"].mean()),
                        "with_history_logp": float(s_hist["logp"].mean()),
                        "with_history_top1": float(s_hist["top1"].mean()),
                        "history_minus_content": h8, "history_coefficients_full_dev": hist_coef},
            "drift": {"interaction_minus_content": h9, "rolling_origin_top1_by_block_start": blocks},
        }
        print(f"  {trace:>11}  H8 history-content {h8['mean']:+.3f} [{h8['ci95'][0]:+.3f}, {h8['ci95'][1]:+.3f}]"
              f"  (top1 {s_base['top1'].mean():.0%} -> {s_hist['top1'].mean():.0%};"
              f" coef prev {hist_coef['dist_prev']:+.2f}, nearest {hist_coef['dist_nearest_past']:+.2f})"
              f" | H9 drift-content {h9['mean']:+.3f} [{h9['ci95'][0]:+.3f}, {h9['ci95'][1]:+.3f}]"
              f" | RO top1 by block {[round(v, 1) for v in blocks.values()]}")
    experiment.save_result(args.out, {"traces": out}, cfg)


if __name__ == "__main__":
    main()

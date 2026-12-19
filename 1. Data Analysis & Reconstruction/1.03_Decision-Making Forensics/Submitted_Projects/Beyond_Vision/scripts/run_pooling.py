"""Do gpt0 and gpt1 need separate coefficients? (review point R2, decision D-014)

Four conditional-logit models on the 70 shared DEV steps, identical features and
identical step-grouped outer folds, hyper-parameters tuned inside each training fold:

  shared       one coefficient vector for both traces
  scaled       one direction, trace-specific positive sharpness
  partial      common vector + penalised trace deviations
  independent  one vector per trace

Evidence = paired differences of out-of-fold log scores per step, with a bootstrap
interval over steps. DEV only: this is model selection, not independent validation.

    python scripts/run_pooling.py [--config configs/dev_experiments.json]
"""
import argparse

import numpy as np

from dmf import choice, evaluate, experiment, features

TRACES = ("gpt0", "gpt1")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dev_experiments.json")
    ap.add_argument("--out", default="reports/pooling_gpt01_dev.json")
    args = ap.parse_args()
    cfg = experiment.load_config(args.config)
    cv = cfg["cv"]

    x = features.feature_matrix(experiment.dev_content("A"), cfg["content_features"])
    y = experiment.dev_choices(TRACES)
    y_rep = np.broadcast_to(y, (cv["repeats"],) + y.shape)

    per_step, summary, hypers = {}, {}, {}
    for mode in choice.MODES:
        res = evaluate.nested_cv(x, y, mode, cfg["grids"][mode], cv["outer_k"], cv["inner_k"],
                                 cv["repeats"], cfg["seed"])
        scores = evaluate.decision_scores(res["logp"], y_rep)          # each (repeats, A, T)
        per_step[mode] = scores["logp"].mean(0)                         # (A, T)
        summary[mode] = {t: {k: float(v[:, a].mean()) for k, v in scores.items()}
                         for a, t in enumerate(TRACES)}
        hypers[mode] = res["hyper"]
        line = " | ".join(f"{t}: top1 {summary[mode][t]['top1']:.1%} logp {summary[mode][t]['logp']:.3f}"
                          f" rank {summary[mode][t]['rank']:.2f}" for t in TRACES)
        print(f"{mode:>11}  {line}")
    print(f"    uniform  logp {evaluate.UNIFORM_LOGP:.3f}, top1 5.0%, rank 0.50")

    comparisons = {}
    for better, worse in [("independent", "shared"), ("independent", "scaled"),
                          ("independent", "partial"), ("partial", "shared"), ("scaled", "shared")]:
        diff = (per_step[better] - per_step[worse]).mean(0)             # per step, mean over traces
        mean, lo, hi = evaluate.bootstrap_mean_ci(diff, cfg["bootstrap_ci_draws"], cfg["seed"])
        comparisons[f"{better}_minus_{worse}"] = {"mean": mean, "ci95": [lo, hi]}
        print(f"  {better} - {worse}: {mean:+.3f} nats/decision  [{lo:+.3f}, {hi:+.3f}]")

    for mode in choice.MODES:                                          # each model against uniform
        mean, lo, hi = evaluate.bootstrap_mean_ci(per_step[mode].mean(0) - evaluate.UNIFORM_LOGP,
                                                  cfg["bootstrap_ci_draws"], cfg["seed"])
        comparisons[f"{mode}_minus_uniform"] = {"mean": mean, "ci95": [lo, hi]}
        print(f"  {mode} - uniform: {mean:+.3f} nats/decision  [{lo:+.3f}, {hi:+.3f}]")

    coef, _, hyper = evaluate.fit_full(x, y, "independent", cfg["grids"]["independent"],
                                       cv["inner_k"], cfg["seed"])
    partial, _, partial_hyper = evaluate.fit_full(x, y, "partial", cfg["grids"]["partial"],
                                                  cv["inner_k"], cfg["seed"])
    cosine = float(coef[0] @ coef[1] / (np.linalg.norm(coef[0]) * np.linalg.norm(coef[1])))
    print(f"  cosine between independent gpt0 and gpt1 coefficient vectors: {cosine:+.2f}")
    print(f"  partial-pooling penalties chosen on all DEV steps: {partial_hyper}")
    experiment.save_result(args.out, {
        "traces": TRACES, "summary": summary, "comparisons": comparisons,
        "independent_coefficients": {t: dict(zip(cfg["content_features"], coef[a])) for a, t in enumerate(TRACES)},
        "independent_hyper": hyper, "partial_hyper": partial_hyper, "coefficient_cosine": cosine,
        "hyper_per_fold": hypers,
    }, cfg)


if __name__ == "__main__":
    main()

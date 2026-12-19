"""Per-trace content models on DEV, with ablations and comparators for the GPT traces.

1. Every set-A trace: regularised conditional logit on the content features,
   nested step-grouped CV (hyper-parameters tuned inside training folds).
2. gpt0, gpt1 only:
   * coefficients with a bootstrap of the whole pipeline (stability, not causality);
   * family ablations (drop one family / one family alone);
   * comparators: + set-context distinctiveness, + list-position terms,
     features computed on per-patch rescaled ("display") patches.
   Each comparison is a paired difference of out-of-fold log scores per step.

DEV only: this is model selection, not independent validation.

    python scripts/run_per_trace.py [--config configs/dev_experiments.json]
"""
import argparse

import numpy as np

from dmf import evaluate, experiment, features

GPT = ("gpt0", "gpt1")


def cv_scores(x, y, cfg):
    cv = cfg["cv"]
    res = evaluate.nested_cv(x, y, "independent", cfg["grids"]["independent"], cv["outer_k"],
                             cv["inner_k"], cv["repeats"], cfg["seed"])
    y_rep = np.broadcast_to(np.atleast_2d(y), (cv["repeats"], 1, len(y)))
    scores = evaluate.decision_scores(res["logp"], y_rep)
    scores["implied_top1"] = np.exp(res["logp"]).max(-1)   # model-implied expected top-1
    return {k: v[:, 0] for k, v in scores.items()}          # each (repeats, T)


def paired(a, b, cfg):
    diff = a["logp"].mean(0) - b["logp"].mean(0)
    mean, lo, hi = evaluate.bootstrap_mean_ci(diff, cfg["bootstrap_ci_draws"], cfg["seed"])
    return {"mean": mean, "ci95": [lo, hi]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dev_experiments.json")
    ap.add_argument("--out", default="reports/per_trace_dev.json")
    args = ap.parse_args()
    cfg = experiment.load_config(args.config)
    names = cfg["content_features"]

    raw = experiment.dev_content("A")
    x = features.feature_matrix(raw, names)
    out = {"traces": {}, "gpt": {}}

    print("content model, nested CV on DEV (uniform: top1 5.0%, logp -2.996, rank 0.50)")
    base = {}
    for trace in experiment.SET_A_TRACES:
        y = experiment.dev_choices([trace])[0]
        base[trace] = cv_scores(x, y, cfg)
        s = {k: float(v.mean()) for k, v in base[trace].items()}
        out["traces"][trace] = s
        print(f"  {trace:>11}: top1 {s['top1']:.1%}  top3 {s['top3']:.1%}  logp {s['logp']:.3f}"
              f"  rank {s['rank']:.2f}  model-implied top1 {s['implied_top1']:.1%}")

    disp = features.feature_matrix(experiment.dev_display_content("A"), names)
    distinct = features.distinctiveness(x)[..., None]
    index = features.feature_matrix(features.index_features(70), ("index_lin", "index_row", "index_col"))

    for trace in GPT:
        y = experiment.dev_choices([trace])[0]
        res = {}

        coef, _, hyper = evaluate.fit_full(x, y, "independent", cfg["grids"]["independent"],
                                           cfg["cv"]["inner_k"], cfg["seed"])
        boot = evaluate.bootstrap_coefficients(x, y, "independent", cfg["grids"]["independent"],
                                               cfg["bootstrap_coefficients"], cfg["cv"]["inner_k"],
                                               cfg["seed"])[:, 0]
        res["hyper"] = hyper
        res["coefficients"] = {
            n: {"estimate": float(coef[0, i]),
                "boot_ci95": [float(np.percentile(boot[:, i], 2.5)), float(np.percentile(boot[:, i], 97.5))],
                "sign_stability": float((np.sign(boot[:, i]) == np.sign(coef[0, i])).mean())}
            for i, n in enumerate(names)}
        print(f"\n{trace}: standardised coefficients (lam={hyper['lam']}), bootstrap 95% interval, sign stability")
        for n, c in sorted(res["coefficients"].items(), key=lambda kv: -abs(kv[1]["estimate"])):
            print(f"  {n:>12} {c['estimate']:+.2f}  [{c['boot_ci95'][0]:+.2f}, {c['boot_ci95'][1]:+.2f}]"
                  f"  {c['sign_stability']:.0%}")

        res["ablation"] = {}
        print("  family ablation: change in out-of-fold log score, nats/decision [95% CI]")
        for family, members in features.CONTENT_FAMILIES.items():
            keep = [n for n in names if n not in members]
            only = [n for n in names if n in members]
            without = cv_scores(features.feature_matrix(raw, keep), y, cfg)
            alone = cv_scores(features.feature_matrix(raw, only), y, cfg)
            res["ablation"][family] = {
                "full_minus_without": paired(base[trace], without, cfg),
                "alone_logp": float(alone["logp"].mean()), "alone_top1": float(alone["top1"].mean())}
            d = res["ablation"][family]["full_minus_without"]
            print(f"    drop {family:<9} costs {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
                  f" | {family} alone: logp {alone['logp'].mean():.3f}, top1 {alone['top1'].mean():.1%}")

        res["comparators"] = {}
        variants = {
            "plus_distinctiveness": np.concatenate([x, distinct], -1),
            "plus_index": np.concatenate([x, index], -1),
            "display_instead_of_raw": disp,
            "raw_plus_display": np.concatenate([x, disp], -1),
        }
        print("  comparators: variant minus content model, nats/decision [95% CI]")
        for label, xv in variants.items():
            sv = cv_scores(xv, y, cfg)
            d = paired(sv, base[trace], cfg)
            res["comparators"][label] = {**d, "top1": float(sv["top1"].mean()), "logp": float(sv["logp"].mean())}
            print(f"    {label:<24} {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
                  f"  (top1 {sv['top1'].mean():.1%})")
        out["gpt"][trace] = res

    experiment.save_result(args.out, out, cfg)


if __name__ == "__main__":
    main()

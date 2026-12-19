"""Representation experiments required by decision D-026. DEV only (steps 0-69).

Three representations of the same candidates, each with the 11 content features:
  raw      features of the patch as stored
  display  features of the per-patch min-max rescaled patch
  both     the two sets side by side (22 features)

(A) CONTROLLED COMPARISON - is the gpt0/gpt1 heterogeneity a property of the traces or
    of the representation? Shared, scaled, partial and independent models are compared
    under one FIXED representation at a time, on identical folds. Differences between
    pooling modes are read within a representation only.

(B) OPTIMISED PREDICTION - how well does the whole pipeline predict when each trace's
    representation is chosen, together with the ridge penalty, by the inner CV loop?
    The outer test fold never takes part in that choice. The number reported is the
    performance of the selection procedure, not of a hand-picked representation.

The two answers have different meanings and are stored and printed separately.

    python scripts/run_representation.py [--config configs/dev_experiments.json]
"""
import argparse
from collections import Counter

import numpy as np

from dmf import choice, evaluate, experiment, features

GPT = ("gpt0", "gpt1")
REPS = ("raw", "display", "both")
PAIRS = [("independent", "shared"), ("independent", "scaled"), ("independent", "partial"),
         ("partial", "shared"), ("scaled", "shared")]


def ci(diff, cfg):
    mean, lo, hi = evaluate.bootstrap_mean_ci(diff, cfg["bootstrap_ci_draws"], cfg["seed"])
    return {"mean": mean, "ci95": [lo, hi]}


def show(d):
    return f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dev_experiments.json")
    ap.add_argument("--out", default="reports/representation_dev.json")
    args = ap.parse_args()
    cfg = experiment.load_config(args.config)
    cv, names = cfg["cv"], cfg["content_features"]

    raw = features.feature_matrix(experiment.dev_content("A"), names)
    disp = features.feature_matrix(experiment.dev_display_content("A"), names)
    designs = {"raw": raw, "display": disp, "both": np.concatenate([raw, disp], -1)}
    assert tuple(designs) == REPS

    def run(x, y, mode):
        res = evaluate.nested_cv(x, y, mode, cfg["grids"][mode], cv["outer_k"], cv["inner_k"],
                                 cv["repeats"], cfg["seed"])
        y2 = np.atleast_2d(y)
        scores = evaluate.decision_scores(res["logp"], np.broadcast_to(y2, (cv["repeats"],) + y2.shape))
        scores["implied_top1"] = np.exp(res["logp"]).max(-1)
        return {k: v.mean(0) for k, v in scores.items()}, res["hyper"]      # each (A, T)

    # ------------------------------------------------------------- (A) controlled comparison
    y_gpt = experiment.dev_choices(GPT)
    controlled, per_step = {}, {}
    print("(A) CONTROLLED COMPARISON: pooling modes under a fixed representation (gpt0, gpt1)")
    for rep in REPS:
        block = {"summary": {}, "comparisons": {}}
        for mode in choice.MODES:
            scores, _ = run(designs[rep], y_gpt, mode)
            per_step[rep, mode] = scores["logp"]
            block["summary"][mode] = {t: {k: float(v[a].mean()) for k, v in scores.items()}
                                      for a, t in enumerate(GPT)}
        for better, worse in PAIRS:
            block["comparisons"][f"{better}_minus_{worse}"] = ci(
                (per_step[rep, better] - per_step[rep, worse]).mean(0), cfg)
        for mode in choice.MODES:
            block["comparisons"][f"{mode}_minus_uniform"] = ci(
                per_step[rep, mode].mean(0) - evaluate.UNIFORM_LOGP, cfg)
        coef, _, hyper = evaluate.fit_full(designs[rep], y_gpt, "independent", cfg["grids"]["independent"],
                                           cv["inner_k"], cfg["seed"])
        block["independent_coefficient_cosine"] = float(
            coef[0] @ coef[1] / (np.linalg.norm(coef[0]) * np.linalg.norm(coef[1])))
        block["independent_hyper_full_dev"] = hyper
        controlled[rep] = block
        print(f"  representation = {rep}")
        for mode in choice.MODES:
            s = block["summary"][mode]
            print(f"    {mode:>11}  " + " | ".join(
                f"{t}: top1 {s[t]['top1']:.1%} logp {s[t]['logp']:.3f}" for t in GPT))
        for key in ("independent_minus_shared", "independent_minus_scaled", "independent_minus_partial",
                    "shared_minus_uniform"):
            print(f"    {key.replace('_', ' ')}: {show(block['comparisons'][key])}")
        print(f"    cosine of independent gpt0/gpt1 vectors: {block['independent_coefficient_cosine']:+.2f}")

    # Effect of the representation itself, pooling mode held fixed. This is NOT a statement about traces differing.
    rep_effect = {}
    print("  effect of the representation with the pooling mode held fixed (independent), per trace:")
    for other in ("display", "both"):
        rep_effect[f"{other}_minus_raw"] = {
            t: ci(per_step[other, "independent"][a] - per_step["raw", "independent"][a], cfg)
            for a, t in enumerate(GPT)}
        print(f"    {other} - raw: " + " | ".join(
            f"{t} {show(rep_effect[f'{other}_minus_raw'][t])}" for t in GPT))

    # ------------------------------------------------------------- (B) optimised prediction
    optimised = {}
    print("\n(B) OPTIMISED PREDICTION: representation and ridge penalty chosen by inner CV, per trace")
    for trace in experiment.SET_A_TRACES:
        y = experiment.dev_choices([trace])[0]
        sel, hypers = run(designs, y, "independent")
        fixed = {rep: run(designs[rep], y, "independent")[0] for rep in REPS}
        _, _, full_hyper = evaluate.fit_full(designs, y, "independent", cfg["grids"]["independent"],
                                             cv["inner_k"], cfg["seed"])
        counts = Counter(h[evaluate.REP_KEY] for h in hypers)
        optimised[trace] = {
            "selected": {k: float(v.mean()) for k, v in sel.items()},
            "fixed": {rep: {k: float(v.mean()) for k, v in fixed[rep].items()} for rep in REPS},
            "selected_minus_fixed": {rep: ci(sel["logp"][0] - fixed[rep]["logp"][0], cfg) for rep in REPS},
            "selected_minus_uniform": ci(sel["logp"][0] - evaluate.UNIFORM_LOGP, cfg),
            "representation_chosen_in_outer_folds": {rep: counts.get(rep, 0) for rep in REPS},
            "chosen_on_all_dev_steps": full_hyper,
        }
        o = optimised[trace]
        print(f"  {trace:>11}: top1 {o['selected']['top1']:.1%}  top3 {o['selected']['top3']:.1%}"
              f"  logp {o['selected']['logp']:.3f}  implied {o['selected']['implied_top1']:.1%}"
              f" | chosen in 25 folds {o['representation_chosen_in_outer_folds']}"
              f" | all DEV: {full_hyper}"
              f" | selected - raw {show(o['selected_minus_fixed']['raw'])}")

    experiment.save_result(args.out, {
        "representations": {"raw": "features of the stored patch",
                            "display": "features of the per-patch min-max rescaled patch",
                            "both": "raw and display features side by side"},
        "controlled_comparison": {"traces": GPT, "by_representation": controlled,
                                  "representation_effect_independent": rep_effect},
        "optimised_prediction": optimised,
        "interval_note": "bootstrap over steps of the mean paired out-of-fold log-score difference; "
                         "conditional on the fold assignment and the fitted models",
    }, cfg)


if __name__ == "__main__":
    main()

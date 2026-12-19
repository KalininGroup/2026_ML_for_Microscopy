"""Planted-objective recovery benchmark (plan v0.2 section 5.3; review point R6).

Simulated agents with a KNOWN utility choose on the real set-A DEV candidate sets
(70 steps, as many as a real trace offers for fitting). The production pipeline
(standardise, tune ridge by grouped CV, fit) is applied unchanged. Predictions are then
scored on fresh simulated choices on the set-B candidate sets (100 steps, label-free
candidates, new combinations of the same image).

Scenarios
  gpt0_like x{1,2}, gpt1_like x{1,2} : truth = the coefficient vector fitted to that GPT
                                       trace on DEV, at its fitted and at double sharpness
  sparse_sharp                       : 3 planted features, near-deterministic
  omitted_nonlinear                  : prefers intermediate brightness, -k |mean - median|,
                                       which no linear term of the library represents

This shows recoverability under simulated assumptions. It does not measure GPT's noise,
and a recovery rate here is a property of the method, not evidence about a real trace.
Design, formulas and provenance of every scenario: docs/RECOVERY_BENCHMARK.md.

    python scripts/run_recovery.py [--config configs/dev_experiments.json] [--reps 30]
"""
import argparse

import numpy as np
from scipy import stats

from dmf import choice, dataset, evaluate, experiment, features


def simulate(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (u + rng.gumbel(size=u.shape)).argmax(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dev_experiments.json")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default="reports/recovery_benchmark.json")
    args = ap.parse_args()
    cfg = experiment.load_config(args.config)
    names, grid, inner_k = cfg["content_features"], cfg["grids"]["independent"], cfg["cv"]["inner_k"]

    sets = dataset.load_candidate_sets()
    xa_raw = features.feature_matrix(experiment.dev_content("A"), names)
    xb_raw = features.feature_matrix(features.content_features(sets["B"].patches), names)
    ref = choice.Standardiser.fit(xa_raw)          # truth is defined on this scale
    xa, xb = ref.transform(xa_raw), ref.transform(xb_raw)

    gpt_coef = {}
    for trace in ("gpt0", "gpt1"):
        coef, scaler, _ = evaluate.fit_full(xa_raw, experiment.dev_choices([trace]), "independent", grid,
                                            inner_k, cfg["seed"])
        gpt_coef[trace] = coef[0] * ref.scale / scaler.scale   # identical scaler, kept explicit
    sparse = np.zeros(len(names))
    sparse[[names.index("mean"), names.index("ridge_dark"), names.index("stripe_peak")]] = [5.0, 3.5, -2.5]  # unequal, so "top feature" is well defined

    mean_idx = names.index("mean")
    centre = np.median(xa[..., mean_idx])
    # Provenance of each planted objective (lead's request, D-028): does its design use GPT DEV labels?
    provenance = {
        "gpt0_like_x1": "coefficients fitted to gpt0 on set-A DEV (uses GPT DEV labels)",
        "gpt0_like_x2": "2 x the gpt0 DEV coefficients (uses GPT DEV labels)",
        "gpt1_like_x1": "coefficients fitted to gpt1 on set-A DEV (uses GPT DEV labels)",
        "gpt1_like_x2": "2 x the gpt1 DEV coefficients (uses GPT DEV labels)",
        "sparse_sharp": "hand-set weights on mean, ridge_dark, stripe_peak; no labels used, but written after "
                        "DEV results were known; weights changed once from (4, 4, -4) to break a tie",
        "omitted_nonlinear": "hand-set -3 |mean - median(mean)| in set-A DEV standardised units; no labels used, "
                             "but written after DEV results were known",
    }
    scenarios = {
        "gpt0_like_x1": ("linear", gpt_coef["gpt0"]),
        "gpt0_like_x2": ("linear", 2 * gpt_coef["gpt0"]),
        "gpt1_like_x1": ("linear", gpt_coef["gpt1"]),
        "gpt1_like_x2": ("linear", 2 * gpt_coef["gpt1"]),
        "sparse_sharp": ("linear", sparse),
        "omitted_nonlinear": ("nonlinear", 3.0),
    }

    def utility(kind, param, x):
        return x @ param if kind == "linear" else -param * np.abs(x[..., mean_idx] - centre)

    rng = np.random.default_rng([cfg["seed"], 2024])
    out = {}
    print(f"{args.reps} replicates per scenario; fit on 70 set-A DEV steps, score on 100 set-B steps")
    print(f"{'scenario':>18} {'oracle top1':>11} {'fitted top1':>11} {'logp gap':>9} {'implied':>8}"
          f" {'cosine':>13} {'sign ok':>8} {'top feat ok':>11}")
    for label, (kind, param) in scenarios.items():
        ua, ub = utility(kind, param, xa), utility(kind, param, xb)
        oracle_logp_b = ub - np.log(np.exp(ub - ub.max(-1, keepdims=True)).sum(-1, keepdims=True)) - ub.max(-1, keepdims=True)
        rows = []
        for _ in range(args.reps):
            ya, yb = simulate(ua, rng), simulate(ub, rng)
            coef, scaler, hyper = evaluate.fit_full(xa_raw, ya, "independent", grid, inner_k, cfg["seed"])
            est = coef[0] * ref.scale / scaler.scale
            logp = choice.log_probs(scaler.transform(xb_raw), coef)[0]
            fitted = evaluate.decision_scores(logp, yb)
            oracle = evaluate.decision_scores(oracle_logp_b, yb)
            row = {"oracle_top1": oracle["top1"].mean(), "fitted_top1": fitted["top1"].mean(),
                   "logp_gap": fitted["logp"].mean() - oracle["logp"].mean(),
                   "implied_top1": np.exp(logp).max(-1).mean(), "lam": hyper["lam"]}
            if kind == "linear":
                big = np.abs(param) >= 0.3 * np.abs(param).max()
                row["cosine"] = est @ param / (np.linalg.norm(est) * np.linalg.norm(param) + 1e-12)
                row["sign_ok"] = float(np.mean(np.sign(est[big]) == np.sign(param[big])))
                row["top_feature_ok"] = float(np.argmax(np.abs(est)) == np.argmax(np.abs(param)))
                row["estimated_top_feature"] = names[int(np.argmax(np.abs(est)))]
            rows.append(row)
        numeric = [k for k in rows[0] if k != "estimated_top_feature"]
        summary = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
                   for k in numeric}
        # 95 % interval of the replicate mean (t, n - 1 d.f.); Wilson interval for the top-feature rate
        t_crit = float(stats.t.ppf(0.975, args.reps - 1))
        interval = {k: [summary[k][0] - t_crit * np.std([r[k] for r in rows], ddof=1) / np.sqrt(args.reps),
                        summary[k][0] + t_crit * np.std([r[k] for r in rows], ddof=1) / np.sqrt(args.reps)]
                    for k in numeric if k not in ("top_feature_ok", "lam")}
        out[label] = {"kind": kind, "truth": (param.tolist() if kind == "linear" else param),
                      "provenance": provenance[label], "summary_mean_sd": summary,
                      "mean_ci95_over_replicates": interval, "replicates": rows}
        if kind == "linear":
            order = np.argsort(-np.abs(param))
            hits = int(round(sum(r["top_feature_ok"] for r in rows)))
            picked = [r["estimated_top_feature"] for r in rows]
            out[label].update({
                "truth_by_feature": dict(zip(names, param.tolist())),
                "truth_top_feature": names[int(order[0])],
                "truth_second_feature": names[int(order[1])],
                "truth_top_to_second_ratio": float(abs(param[order[0]]) / abs(param[order[1]])),
                "top_feature_hits": hits,
                "top_feature_wilson95": list(evaluate.wilson_interval(hits, args.reps)),
                "estimated_top_feature_counts": {n: picked.count(n) for n in sorted(set(picked))},
            })
        fmt = lambda k, pct=True: (f"{summary[k][0]:.0%}" if pct else f"{summary[k][0]:+.3f}") if k in summary else "-"
        cos = f"{summary['cosine'][0]:.2f}±{summary['cosine'][1]:.2f}" if "cosine" in summary else "-"
        print(f"{label:>18} {fmt('oracle_top1'):>11} {fmt('fitted_top1'):>11} {fmt('logp_gap', False):>9}"
              f" {fmt('implied_top1'):>8} {cos:>13} {fmt('sign_ok'):>8} {fmt('top_feature_ok'):>11}")
    experiment.save_result(args.out, {
        "reps": args.reps, "scenarios": out,
        "design": {
            "noise": "i.i.d. standard Gumbel added to each candidate's utility, i.e. an exact multinomial logit",
            "rng": "numpy default_rng([config seed, 2024]); one stream, scenarios in the order listed, "
                   "per replicate: fit-set choices then scoring-set choices",
            "fit": "70 set-A DEV candidate sets; production pipeline (standardise, tune ridge by 4-fold grouped CV, refit)",
            "score": "100 set-B candidate sets (candidates only; no recorded label is read), fresh simulated choices",
            "oracle": "the planted utility itself, scored on the same simulated scoring-set choices",
            "partition_note": "the 'partition' field above is the default of save_result; GPT DEV labels enter "
                              "only through the gpt*_like truths",
        },
        "note": "truth on the scale of the set-A DEV standardiser"}, cfg)


if __name__ == "__main__":
    main()

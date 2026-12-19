"""Numerical checks of the optimiser (review round 2, R2-02). DEV only, gpt0 and gpt1.

1. Every mode and every grid point, fitted on all 70 DEV steps: optimiser status, largest
   gradient entry, and the distance from a solution computed with much tighter tolerances.
2. The scaled model (non-convex, anchored on the first agent): ten random starts and the
   reversed anchor, compared by penalised objective, in-sample log score and coefficients.
3. Nested CV of the scaled model with the anchor reversed, against the reported run.

Writes reports/optimizer_checks_dev.json.
"""
import itertools
import warnings

import numpy as np

from dmf import choice, evaluate, experiment, features, io

GPT = ("gpt0", "gpt1")
TIGHT = {"ftol": 1e-15, "gtol": 1e-10, "maxiter": 50000, "maxfun": 50000}
N_STARTS = 10


def mean_logp(x, coef, y):
    return float(evaluate.decision_scores(choice.log_probs(x, coef), y)["logp"].mean())


def scaled_objective(x, coef, y, lam):
    """Penalised objective of the scaled model, recomputed from the fitted (A, F) matrix (anchor = agent 0)."""
    nll, _ = choice._nll_and_grad(coef, x, y)
    w = coef[0]
    theta = np.log(np.linalg.norm(coef[1:], axis=1) / np.linalg.norm(w))
    return float(nll + 0.5 * lam * (w ** 2).sum() + 0.5 * choice._THETA_RIDGE * (theta ** 2).sum())


def main() -> None:
    root = io.project_root()
    cfg = experiment.load_config(root / "configs/dev_experiments.json")
    names, seed, cv = cfg["content_features"], cfg["seed"], cfg["cv"]
    raw = features.feature_matrix(experiment.dev_content("A"), names)
    disp = features.feature_matrix(experiment.dev_display_content("A"), names)
    designs = {"raw": raw, "both": np.concatenate([raw, disp], -1)}
    y = experiment.dev_choices(GPT)
    warnings.simplefilter("ignore", choice.ConvergenceWarning)

    tolerance = {}
    for rep, design in designs.items():
        x = choice.Standardiser.fit(design).transform(design)
        for mode in choice.MODES:
            rows = []
            for hyper in evaluate.expand_grid(cfg["grids"][mode]):
                choice.fit_report(reset=True)
                default = choice.fit(x, y, mode, **hyper)
                status = choice.fit_report(reset=True)[mode]
                tight = choice.fit(x, y, mode, **hyper, options=TIGHT)
                rows.append({**hyper, "converged": status["not_converged"] == 0, "message": next(iter(status["messages"])),
                             "max_abs_gradient": status["max_abs_gradient"],
                             "max_abs_coef_difference_from_tight": float(np.abs(default - tight).max()),
                             "logp_difference_from_tight": mean_logp(x, default, y) - mean_logp(x, tight, y)})
            tolerance[f"{rep}/{mode}"] = rows
            print(f"{rep:>4} {mode:>11}: all converged {all(r['converged'] for r in rows)};"
                  f" max |coef - tight| {max(r['max_abs_coef_difference_from_tight'] for r in rows):.1e};"
                  f" max |logp - tight| {max(abs(r['logp_difference_from_tight']) for r in rows):.1e}")

    scaled = {}
    rng = np.random.default_rng([seed, 61])
    for rep, design in designs.items():
        x = choice.Standardiser.fit(design).transform(design)
        n_feat = x.shape[-1]
        for lam in cfg["grids"]["scaled"]["lam"]:
            base = choice.fit(x, y, "scaled", lam=lam, options=TIGHT)
            starts = [choice.fit(x, y, "scaled", lam=lam, options=TIGHT,
                                 start=np.concatenate([rng.normal(0, 0.5, n_feat), rng.normal(0, 1.0, 1)]))
                      for _ in range(N_STARTS)]
            objective = [scaled_objective(x, c, y, lam) for c in starts]
            reverse = choice.fit(x, y[::-1], "scaled", lam=lam, options=TIGHT)[::-1]     # anchor on gpt1
            scaled[f"{rep}/lam={lam}"] = {
                "objective_default_start": scaled_objective(x, base, y, lam),
                "objective_random_starts": {"min": min(objective), "max": max(objective)},
                "random_starts_below_default": int(sum(o < scaled_objective(x, base, y, lam) - 1e-6 for o in objective)),
                "max_abs_coef_difference_across_starts": float(max(np.abs(c - base).max() for c in starts)),
                "logp_default_start": mean_logp(x, base, y),
                "logp_random_starts": {"min": min(mean_logp(x, c, y) for c in starts), "max": max(mean_logp(x, c, y) for c in starts)},
                "scale_gpt1_over_gpt0": float(np.linalg.norm(base[1]) / np.linalg.norm(base[0])),
                "reversed_anchor": {"logp": mean_logp(x, reverse, y),
                                    "scale_gpt1_over_gpt0": float(np.linalg.norm(reverse[1]) / np.linalg.norm(reverse[0])),
                                    "cosine_with_default": float((base[0] @ reverse[0]) / np.linalg.norm(base[0]) / np.linalg.norm(reverse[0]))},
            }
            r = scaled[f"{rep}/lam={lam}"]
            print(f"scaled {rep:>4} lam {lam:>5}: objective {r['objective_default_start']:.4f}, random starts "
                  f"[{r['objective_random_starts']['min']:.4f}, {r['objective_random_starts']['max']:.4f}], "
                  f"{r['random_starts_below_default']} below default; logp {r['logp_default_start']:.4f}; "
                  f"reversed anchor logp {r['reversed_anchor']['logp']:.4f}, cosine {r['reversed_anchor']['cosine_with_default']:+.3f}")

    nested = {}
    choice.fit_report(reset=True)
    for rep, design in designs.items():
        runs = {"anchor gpt0 (reported)": (y, slice(None)), "anchor gpt1": (y[::-1], slice(None, None, -1))}
        logp = {}
        for label, (labels, back) in runs.items():
            res = evaluate.nested_cv(design, labels, "scaled", cfg["grids"]["scaled"], cv["outer_k"], cv["inner_k"], cv["repeats"], seed)
            logp[label] = evaluate.decision_scores(res["logp"], np.broadcast_to(labels, res["logp"].shape[:-1]))["logp"].mean(0)[back]
        for mode in ("independent", "shared"):                     # convex references on the same folds
            res = evaluate.nested_cv(design, y, mode, cfg["grids"][mode], cv["outer_k"], cv["inner_k"], cv["repeats"], seed)
            logp[mode] = evaluate.decision_scores(res["logp"], np.broadcast_to(y, res["logp"].shape[:-1]))["logp"].mean(0)

        def paired(u, v):
            mean, lo, hi = evaluate.bootstrap_mean_ci((u - v).mean(0), cfg["bootstrap_ci_draws"], seed)
            return {"mean": mean, "ci95": [lo, hi]}

        a, b = logp["anchor gpt0 (reported)"], logp["anchor gpt1"]
        nested[rep] = {"logp": {k: float(v.mean()) for k, v in logp.items()},
                       "anchor_gpt1_minus_anchor_gpt0": paired(b, a),
                       "independent_minus_scaled_anchor_gpt0": paired(logp["independent"], a),
                       "independent_minus_scaled_anchor_gpt1": paired(logp["independent"], b),
                       "scaled_anchor_gpt0_minus_shared": paired(a, logp["shared"]),
                       "scaled_anchor_gpt1_minus_shared": paired(b, logp["shared"])}
        print(f"nested CV {rep}: " + ", ".join(f"{k} {v:.4f}" for k, v in nested[rep]["logp"].items()))
        for k, v in nested[rep].items():
            if k != "logp":
                print(f"    {k}: {v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    nested_status = choice.fit_report(reset=True)

    experiment.save_result(root / "reports/optimizer_checks_dev.json", {
        "traces": GPT, "tight_options": TIGHT, "default_vs_tight": tolerance, "scaled_starts": scaled,
        "scaled_nested_cv_anchor": nested, "scaled_nested_cv_optimizer": nested_status}, cfg)


if __name__ == "__main__":
    main()

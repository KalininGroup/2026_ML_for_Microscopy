"""The three explanation models side by side (decision D-033). DEV only.

  gpt0: raw 11 features      gpt1: display 11 features      gpt2: display 11 features

For each: standardised coefficients with a whole-pipeline bootstrap (stability, not
causality), how often each feature and each family leads across bootstrap refits, and
family ablations by nested CV. The models themselves are the ones stored in
reports/final_eval_preview.json; this script adds their uncertainty in one uniform format
for the figures and the report. Writes reports/explanation_models_dev.json.
"""
import json

import numpy as np

from dmf import dataset, evaluate, experiment, features, final, io

CONFIG = "configs/dev_experiments.json"
FAMILY = {n: fam for fam, members in features.CONTENT_FAMILIES.items() for n in members}


def main() -> None:
    root = io.project_root()
    cfg = experiment.load_config(root / CONFIG)
    names, grid, cv, seed = cfg["content_features"], cfg["grids"]["independent"], cfg["cv"], cfg["seed"]
    preview = json.loads((root / "reports/final_eval_preview.json").read_text())
    out = {}
    for trace, key in preview["roles"]["explanation"].items():
        stored = preview["models"][key]
        rep = stored["representation"]
        x = final.designs(dataset.SET_OF_TRACE[trace], names, dataset.DEV_STEPS)[rep]
        y = dataset.load_choices(trace, dataset.DEV_STEPS, purpose="explanation-model uncertainty on DEV")

        def nested(design):
            res = evaluate.nested_cv(design, y, "independent", grid, cv["outer_k"], cv["inner_k"], cv["repeats"], seed)
            return evaluate.decision_scores(res["logp"], np.broadcast_to(y, (cv["repeats"], 1, len(y))))["logp"][:, 0].mean(0)

        def ci(values):
            mean, lo, hi = evaluate.bootstrap_mean_ci(values, cfg["bootstrap_ci_draws"], seed)
            return {"mean": mean, "ci95": [lo, hi]}

        coef, _, hyper = evaluate.fit_full(x, y, "independent", grid, cv["inner_k"], seed)
        assert np.allclose(coef[0], stored["coef"], atol=1e-9) and hyper["lam"] == stored["lam"], trace
        boot = evaluate.bootstrap_coefficients(x, y, "independent", grid, cfg["bootstrap_coefficients"], cv["inner_k"], seed)[:, 0]
        leaders = np.array(names)[np.abs(boot).argmax(1)]
        base = nested(x)
        families = {}
        for fam, members in features.CONTENT_FAMILIES.items():
            keep = [j for j, n in enumerate(names) if n not in members]
            only = [j for j, n in enumerate(names) if n in members]
            families[fam] = {"full_minus_without": ci(base - nested(x[..., keep])),
                             "alone_minus_uniform": ci(nested(x[..., only]) - evaluate.UNIFORM_LOGP)}
        out[trace] = {
            "model": key, "representation": rep, "lam": hyper["lam"],
            "nested_cv_logp_minus_uniform": ci(base - evaluate.UNIFORM_LOGP),
            "coefficients": {n: {"estimate": float(coef[0, j]),
                                 "boot_ci95": [float(np.percentile(boot[:, j], 2.5)), float(np.percentile(boot[:, j], 97.5))],
                                 "sign_stability": float((np.sign(boot[:, j]) == np.sign(coef[0, j])).mean())}
                             for j, n in enumerate(names)},
            "bootstrap_resamples": len(boot),
            "leader_frequency_by_feature": {n: float((leaders == n).mean()) for n in names},
            "leader_frequency_by_family": {f: float(np.mean([FAMILY[n] == f for n in leaders])) for f in features.CONTENT_FAMILIES},
            "family_ablation": families}
        print(f"\n{trace}: explanation model {key} (lam {hyper['lam']}); nested-CV log score - uniform "
              f"{out[trace]['nested_cv_logp_minus_uniform']['mean']:+.3f}")
        for n, c in sorted(out[trace]["coefficients"].items(), key=lambda kv: -abs(kv[1]["estimate"])):
            print(f"  {n:>12} {c['estimate']:+.2f}  [{c['boot_ci95'][0]:+.2f}, {c['boot_ci95'][1]:+.2f}]  {c['sign_stability']:.0%}")
        print("  leader's family: " + ", ".join(f"{f} {v:.0%}" for f, v in out[trace]["leader_frequency_by_family"].items()))
        for fam, v in families.items():
            w, a = v["full_minus_without"], v["alone_minus_uniform"]
            print(f"  family {fam:<9}: drop costs {w['mean']:+.3f} [{w['ci95'][0]:+.3f}, {w['ci95'][1]:+.3f}]; "
                  f"alone {a['mean']:+.3f} [{a['ci95'][0]:+.3f}, {a['ci95'][1]:+.3f}]")
    experiment.save_result(root / "reports/explanation_models_dev.json", {"traces": out}, cfg,
                           partition="DEV (steps 0-69): set A for gpt0 and gpt1, set B for gpt2")


if __name__ == "__main__":
    main()

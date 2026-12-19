"""Which feature leads, judged on the real traces? (decision D-028). DEV only.

The recovery benchmark says what the method would do for a simulated agent. Evidence
about a real trace has to come from that trace. Three views, for gpt0 and gpt1, under
the raw representation and under raw + display ("both"):

  1 bootstrap     Refit the whole pipeline on resampled steps. How often is each feature
                  the one with the largest |standardised coefficient|? How often does the
                  leader belong to each family?
  2 leave one out Nested-CV log score of the full model minus the model without one
                  feature (under "both": without its raw and its display column).
  3 alone         Nested-CV log score of each feature on its own, against uniform.

All three are DEV model-selection evidence and stay provisional until LOCKED.

    python scripts/run_leading_feature.py [--config configs/dev_experiments.json]
"""
import argparse
from collections import Counter

import numpy as np

from dmf import evaluate, experiment, features

GPT = ("gpt0", "gpt1")
FAMILY = {n: fam for fam, members in features.CONTENT_FAMILIES.items() for n in members}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dev_experiments.json")
    ap.add_argument("--out", default="reports/leading_feature_dev.json")
    args = ap.parse_args()
    cfg = experiment.load_config(args.config)
    cv, grid, seed, names = cfg["cv"], cfg["grids"]["independent"], cfg["seed"], cfg["content_features"]

    raw = features.feature_matrix(experiment.dev_content("A"), names)
    disp = features.feature_matrix(experiment.dev_display_content("A"), names)
    designs = {"raw": (raw, list(names)), "both": (np.concatenate([raw, disp], -1), list(names) * 2)}

    def logp(x, y):
        res = evaluate.nested_cv(x, y, "independent", grid, cv["outer_k"], cv["inner_k"], cv["repeats"], seed)
        y_rep = np.broadcast_to(y, (cv["repeats"], 1, len(y)))
        return evaluate.decision_scores(res["logp"], y_rep)["logp"].mean(0)[0]

    def ci(diff):
        mean, lo, hi = evaluate.bootstrap_mean_ci(diff, cfg["bootstrap_ci_draws"], seed)
        return {"mean": mean, "ci95": [lo, hi]}

    out = {}
    for trace in GPT:
        y = experiment.dev_choices([trace])[0]
        out[trace] = {}
        for rep, (x, base_names) in designs.items():
            base_names = np.array(base_names)
            coef, _, hyper = evaluate.fit_full(x, y, "independent", grid, cv["inner_k"], seed)
            boot = evaluate.bootstrap_coefficients(x, y, "independent", grid, cfg["bootstrap_coefficients"],
                                                   cv["inner_k"], seed)[:, 0]
            leaders = base_names[np.abs(boot).argmax(1)]
            lead_feature = Counter(leaders.tolist())
            lead_family = Counter(FAMILY[n] for n in leaders)
            n_boot = len(boot)

            full = logp(x, y)
            drop = {n: ci(full - logp(x[..., base_names != n], y)) for n in names}
            alone_scores = {n: logp(x[..., base_names == n], y) for n in names}
            alone = {n: ci(alone_scores[n] - evaluate.UNIFORM_LOGP) for n in names}

            out[trace][rep] = {
                "hyper_all_dev": hyper,
                "point_estimate_leader": str(base_names[np.abs(coef[0]).argmax()]),
                "bootstrap_resamples": n_boot,
                "leader_frequency_by_feature": {n: lead_feature.get(n, 0) / n_boot for n in names},
                "leader_frequency_by_family": {f: lead_family.get(f, 0) / n_boot for f in features.CONTENT_FAMILIES},
                "full_minus_without_feature": drop,
                "feature_alone_minus_uniform": alone,
            }
            r = out[trace][rep]
            top = sorted(r["leader_frequency_by_feature"].items(), key=lambda kv: -kv[1])[:4]
            print(f"\n{trace}, representation {rep} (lam {hyper['lam']}); point-estimate leader: {r['point_estimate_leader']}")
            print("  leader across bootstrap resamples: " + ", ".join(f"{n} {v:.0%}" for n, v in top))
            print("  leader's family: " + ", ".join(f"{f} {v:.0%}" for f, v in r["leader_frequency_by_family"].items()))
            worst = sorted(drop.items(), key=lambda kv: -kv[1]["mean"])[:3]
            print("  costliest to drop: " + "; ".join(
                f"{n} {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" for n, d in worst))
            best = sorted(alone.items(), key=lambda kv: -kv[1]["mean"])[:3]
            print("  best alone (vs uniform): " + "; ".join(
                f"{n} {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" for n, d in best))

    experiment.save_result(args.out, {"traces": out,
                                      "note": "under 'both', a feature's raw and display columns are counted "
                                              "together (leader) and dropped together (leave one out)"}, cfg)


if __name__ == "__main__":
    main()

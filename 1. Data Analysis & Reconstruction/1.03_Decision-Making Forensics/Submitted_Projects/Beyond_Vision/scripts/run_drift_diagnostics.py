"""Why did a deterministic agent (sim1) show a "drift" gain in E-016?  (decision D-027)

E-016 compared a content model with a content x time model by nested CV and found
+0.046 nats [0.008, 0.090] for sim1, an agent that cannot drift. D-024 blamed the
bootstrap interval without testing that. This script tests four candidate causes.

  1 ridge floor     Is the content model pinned at the smallest penalty in the grid, so
                    that any extra column buys sharpness? Rerun with a grid extended
                    downwards.
  2 fold choice     Is the gain an accident of one fold assignment? Rerun with 20 fold
                    seeds.
  3 capacity        Does the gain need *time*? Placebo: permute the time index over steps
                    and rerun the interaction model (200 permutations). If shuffled time
                    gains as much, the extra columns help for another reason.
  4 interval        Does the step-bootstrap interval of a nested-model comparison exclude 0
                    too often when there is no drift? Stationary simulated agents on the
                    real candidate sets (logit agents with the coefficients fitted to
                    gpt0, gpt1, sim1), 60 replicates each.

DEV only (steps 0-69). The stationary agents use DEV-fitted coefficients.

    python scripts/run_drift_diagnostics.py [--config configs/dev_experiments.json]
"""
import argparse
from collections import Counter
from multiprocessing import Pool

import numpy as np

from dmf import choice, evaluate, experiment, features

TRACES = ("gpt0", "gpt1", "simulated0", "simulated1", "simulated2")
FOCUS = ("simulated1", "gpt0", "gpt1")
EXTENDED = {"lam": [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]}
TAU = (np.arange(70) - 34.5) / 70.0


def with_time(x, tau):
    return np.concatenate([x, x * tau[:, None, None]], -1)


def step_logp(x, y, grid, cv, seed):
    res = evaluate.nested_cv(x, y, "independent", grid, cv["outer_k"], cv["inner_k"], cv["repeats"], seed)
    y_rep = np.broadcast_to(y, (cv["repeats"], 1, len(y)))
    return evaluate.decision_scores(res["logp"], y_rep)["logp"].mean(0)[0], res["hyper"]


def compare(job):
    """Interaction model minus content model for one (design, labels, grid, seed, time index)."""
    x, y, grid, cv, seed, tau, n_boot = job
    base, h_base = step_logp(x, y, grid, cv, seed)
    drift, h_drift = step_logp(with_time(x, tau), y, grid, cv, seed)
    mean, lo, hi = evaluate.bootstrap_mean_ci(drift - base, n_boot, seed)
    return {"mean": mean, "ci95": [lo, hi],
            "content_logp": float(base.mean()), "interaction_logp": float(drift.mean()),
            "lam_content": dict(Counter(str(h["lam"]) for h in h_base)),
            "lam_interaction": dict(Counter(str(h["lam"]) for h in h_drift)),
            "per_step_difference": (drift - base).tolist()}


def placebo(job):
    """Mean gain of the interaction model when the time index is the given permutation."""
    x, y, grid, cv, seed, tau, base = job
    drift, _ = step_logp(with_time(x, tau), y, grid, cv, seed)
    return float((drift - base).mean())


def brief(r):
    return f"{r['mean']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dev_experiments.json")
    ap.add_argument("--out", default="reports/drift_diagnostics_dev.json")
    ap.add_argument("--fold-seeds", type=int, default=20)
    ap.add_argument("--permutations", type=int, default=200)
    ap.add_argument("--replicates", type=int, default=60)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cfg = experiment.load_config(args.config)
    cv, grid, seed, n_boot = cfg["cv"], cfg["grids"]["independent"], cfg["seed"], cfg["bootstrap_ci_draws"]

    x = features.feature_matrix(experiment.dev_content("A"), cfg["content_features"])
    labels = {t: experiment.dev_choices([t])[0] for t in TRACES}
    out = {"extended_grid": EXTENDED}

    with Pool(args.workers) as pool:
        # --- reference (E-016 protocol) and cause 1: ridge floor
        ref = dict(zip(TRACES, pool.map(compare, [(x, labels[t], grid, cv, seed, TAU, n_boot) for t in TRACES])))
        ext = dict(zip(TRACES, pool.map(compare, [(x, labels[t], EXTENDED, cv, seed, TAU, n_boot) for t in TRACES])))
        out["reference_grid"], out["extended_grid_result"] = ref, ext
        print("1 RIDGE FLOOR: interaction - content, original grid vs grid extended down to 1e-4")
        for t in TRACES:
            print(f"  {t:>11}  original {brief(ref[t])}  penalties chosen (content) {ref[t]['lam_content']}"
                  f"\n{'':>13}  extended {brief(ext[t])}  penalties chosen (content) {ext[t]['lam_content']}"
                  f"  content logp {ref[t]['content_logp']:.3f} -> {ext[t]['content_logp']:.3f}")

        # --- cause 2: fold assignment
        seeds = [seed + 1000 + i for i in range(args.fold_seeds)]
        out["fold_seeds"] = {}
        print(f"\n2 FOLD CHOICE: {args.fold_seeds} fold seeds, original grid")
        for t in FOCUS:
            runs = pool.map(compare, [(x, labels[t], grid, cv, s, TAU, n_boot) for s in seeds])
            means = np.array([r["mean"] for r in runs])
            above = sum(r["ci95"][0] > 0 for r in runs)
            below = sum(r["ci95"][1] < 0 for r in runs)
            out["fold_seeds"][t] = {"seeds": seeds, "means": means.tolist(),
                                    "ci95": [r["ci95"] for r in runs],
                                    "intervals_above_zero": above, "intervals_below_zero": below}
            print(f"  {t:>11}  mean gain over seeds {means.mean():+.3f}  (min {means.min():+.3f}, max {means.max():+.3f},"
                  f" SD {means.std(ddof=1):.3f});  intervals above 0: {above}/{len(runs)}, below 0: {below}/{len(runs)}")

        # --- cause 3: capacity (time-permutation placebo)
        out["time_permutation"] = {}
        print(f"\n3 CAPACITY: {args.permutations} permutations of the time index, original grid")
        for t in FOCUS:
            base, _ = step_logp(x, labels[t], grid, cv, seed)
            rng = np.random.default_rng([seed, 31, TRACES.index(t)])
            perms = [rng.permutation(TAU) for _ in range(args.permutations)]
            null = np.array(pool.map(placebo, [(x, labels[t], grid, cv, seed, p, base) for p in perms]))
            observed = ref[t]["mean"]
            p_value = float((1 + (null >= observed).sum()) / (1 + len(null)))
            out["time_permutation"][t] = {"observed": observed, "null": null.tolist(),
                                          "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
                                          "null_q05_q50_q95": np.percentile(null, [5, 50, 95]).tolist(),
                                          "share_of_null_above_zero": float((null > 0).mean()),
                                          "p_one_sided": p_value}
            q = out["time_permutation"][t]["null_q05_q50_q95"]
            print(f"  {t:>11}  real time {observed:+.3f};  shuffled time: mean {null.mean():+.3f},"
                  f" 5/50/95 % {q[0]:+.3f}/{q[1]:+.3f}/{q[2]:+.3f}, share > 0: {(null > 0).mean():.0%};"
                  f"  permutation p = {p_value:.3f}")

        # --- cause 4: interval calibration under stationary simulated agents
        ref_scaler = choice.Standardiser.fit(x)
        xs = ref_scaler.transform(x)
        out["stationary_agents"] = {}
        print(f"\n4 INTERVAL: stationary logit agents, {args.replicates} replicates, original grid")
        for t in FOCUS:
            coef, scaler, hyper = evaluate.fit_full(x, labels[t], "independent", grid, cv["inner_k"], seed)
            u = xs @ (coef[0] * ref_scaler.scale / scaler.scale)
            rng = np.random.default_rng([seed, 41, TRACES.index(t)])
            ys = [(u + rng.gumbel(size=u.shape)).argmax(-1) for _ in range(args.replicates)]
            runs = pool.map(compare, [(x, y, grid, cv, seed, TAU, n_boot) for y in ys])
            means = np.array([r["mean"] for r in runs])
            above = sum(r["ci95"][0] > 0 for r in runs)
            below = sum(r["ci95"][1] < 0 for r in runs)
            out["stationary_agents"][f"{t}_like"] = {
                "coefficients": coef[0].tolist(), "lam": hyper["lam"],
                "oracle_top1": float(np.mean([(u.argmax(-1) == y).mean() for y in ys])),
                "means": means.tolist(), "ci95": [r["ci95"] for r in runs],
                "intervals_above_zero": above, "intervals_below_zero": below,
                "share_of_means_above_zero": float((means > 0).mean())}
            print(f"  {t + '-like':>16}  mean gain {means.mean():+.3f} (5/95 % {np.percentile(means, 5):+.3f}/"
                  f"{np.percentile(means, 95):+.3f});  gain > 0 in {(means > 0).mean():.0%};"
                  f"  intervals above 0: {above}/{len(runs)}, below 0: {below}/{len(runs)}")

    experiment.save_result(args.out, out, cfg)


if __name__ == "__main__":
    main()

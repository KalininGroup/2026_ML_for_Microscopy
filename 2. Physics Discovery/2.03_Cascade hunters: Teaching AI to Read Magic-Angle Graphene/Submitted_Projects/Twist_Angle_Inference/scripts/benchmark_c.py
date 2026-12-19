"""Synthetic calibration and held-out benchmark for Role C.

Usage:
    ./.venv/bin/python scripts/benchmark_c.py --calibrate
    ./.venv/bin/python scripts/benchmark_c.py --n-per-cell 50
"""
import argparse
import time
import numpy as np
from cascade_hunters.baseline import Baseline
from cascade_hunters.score import score, report

from ch_team import harness
from ch_team.inference import (
    CascadeMatcher,
    SIGMA_W0W1_FLOOR,
    predict,
    tolerance_point_estimate,
)


def _eval_and_report(name, items, answers, fn, matcher_infer=None):
    t0 = time.perf_counter()
    if matcher_infer is not None:
        sub = {}
        axis_errs = []
        for pid, pe in items.items():
            pred, ax = matcher_infer(pe)
            sub[pid] = pred.row(pid)
            tp = answers[pid]["truth_params"]
            if answers[pid]["profile"] in ("miscalibrated", "mixed") and answers[pid]["level"] == "hard":
                axis_errs.append([
                    abs(ax.v_cnp - tp["V_cnp"]),
                    abs(ax.dv_per_nu - tp["dV_per_nu"]),
                    abs(ax.c_nl - tp["c_nl"]),
                    abs(ax.de0 - tp["dE0"]),
                    abs(ax.gamma_tip - tp["gamma_tip"]),
                ])
    else:
        sub = harness.run_items(fn, items)
        axis_errs = []
    dt = time.perf_counter() - t0

    res = score(sub, answers)
    print(f"\n=== {name} ({len(items)} items in {dt:.1f}s = {1e3 * dt / len(items):.1f} ms/item) ===")
    print(report(res))
    if any("theta_sigma" in r for r in sub.values()):
        mean_ts = float(np.mean([float(r["theta_sigma"]) for r in sub.values()]))
        mean_es = float(np.mean([float(r["eps_sigma"]) for r in sub.values()]))
        print(f"mean reported sigmas: theta_sigma={mean_ts:.4f} deg, eps_sigma={mean_es:.3f}")
    print("by profile (near-hit):")
    for g, r in harness.by(sub, answers, "profile").items():
        print(f"  {g:16s} " + "  ".join(f"{l} {r[l]['near']:.2f}" for l in ("easy", "medium", "hard") if l in r))
    if axis_errs:
        mae = np.mean(axis_errs, axis=0)
        print(
            "hard (miscalibrated+mixed) axis MAE: "
            f"v_cnp={mae[0]:.3f}V, dv={mae[1]:.3f}V/nu, c_nl={mae[2]:.4f}, "
            f"de0={mae[3]:.3f}meV, gamma={mae[4]:.3f}meV/nu"
        )
    return sub, res


def calibrate_params(n_per_cell=60, seed=1003):
    """Evaluate hard-only calibration split (seed=1003) and sweep beta <= 350 + sigma floors."""
    print(f"Generating hard-only calibration split (n_per_cell={n_per_cell}, seed={seed})...")
    items, answers = harness.make_synth_split(n_per_cell=n_per_cell, seed=seed, levels=("hard",))
    matcher = CascadeMatcher()

    B = Baseline()
    base_fn = lambda pe: dict(theta=(p := B.predict(pe["didv"], pe["gate"]))["theta"], eps=p["eps"], w0w1=p["w0w1"])
    _eval_and_report("Baseline (cal split, hard only)", items, answers, base_fn)

    t0 = time.perf_counter()
    cached = {pid: matcher._compute_marginal_terms(pe) for pid, pe in items.items()}
    dt = time.perf_counter() - t0
    print(f"\nCollected marginal terms for {len(items)} hard items in {dt:.1f}s ({1e3 * dt / len(items):.1f} ms/item)")

    for beta in (120.0, 180.0, 250.0, 320.0, 400.0):
        raw_preds = {
            pid: matcher._prediction_from_terms(ba, terms, beta=beta, sigma_theta_floor=0.0, sigma_eps_floor=0.0)[0]
            for pid, (ba, terms) in cached.items()
        }
        sub_raw = {pid: p.row(pid) for pid, p in raw_preds.items()}
        res_raw = score(sub_raw, answers)
        nll = float(np.mean([
            -np.log(max(raw_preds[pid].posterior[answers[pid]["cascade"]], 1e-12))
            for pid in items
        ]))
        miss_maxp = [
            max(raw_preds[pid].posterior.values())
            for pid in items
            if (
                abs(raw_preds[pid].theta - answers[pid]["theta"]) > 0.021
                or abs(raw_preds[pid].eps - answers[pid]["eps"]) > 1.0001
                or abs(raw_preds[pid].w0w1 - answers[pid]["w0w1"]) >= 1e-6
            )
        ]
        miss_str = f"n_miss={len(miss_maxp)} med_maxp={np.median(miss_maxp):.3f}" if miss_maxp else "n_miss=0"
        print(
            f"\n[beta={beta:5.1f}] hard near={res_raw['hard']['near']:.3f} exact={res_raw['hard']['exact']:.3f} "
            f"NLL={nll:.4f} {miss_str} mean_err=({res_raw['hard']['mean_dtheta']:.4f} deg, {res_raw['hard']['mean_deps']:.3f} eps)"
        )

        best_cfg = None
        for st in (0.003, 0.005, 0.007, 0.010):
            for se in (0.10, 0.15, 0.25, 0.35):
                adj = {}
                ts_vals, es_vals = [], []
                for pid, p in raw_preds.items():
                    row = p.row(pid)
                    ts = float(np.hypot(p.theta_sigma, st))
                    es = float(np.hypot(p.eps_sigma, se))
                    row["theta_sigma"] = ts
                    row["eps_sigma"] = es
                    row["w0w1_sigma"] = float(np.hypot(p.w0w1_sigma, SIGMA_W0W1_FLOOR))
                    adj[pid] = row
                    ts_vals.append(ts)
                    es_vals.append(es)
                r = score(adj, answers)
                cov_h = r["hard"]["coverage_2sigma"]
                mean_ts = float(np.mean(ts_vals))
                mean_es = float(np.mean(es_vals))
                pen = abs(cov_h - 0.96) + 2.0 * max(0.0, 0.94 - cov_h) + 0.03 * (mean_ts / 0.01 + mean_es / 0.5)
                cand = (pen, st, se, cov_h, mean_ts, mean_es)
                if best_cfg is None or cand[0] < best_cfg[0]:
                    best_cfg = cand
        _, st, se, ch_cov, mts, mes = best_cfg
        print(
            f"  best floors: theta_floor={st:.3f}, eps_floor={se:.2f} -> "
            f"cov2s hard={ch_cov:.3f}, mean_sigma=({mts:.4f} deg, {mes:.3f} eps)"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--n-per-cell", type=int, default=50, help="items per (level, profile) cell; 50 => 600 items")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--n-workers", type=int, default=1)
    args = ap.parse_args()

    if args.calibrate:
        calibrate_params()
        return

    print(f"Generating held-out synthetic benchmark (n_per_cell={args.n_per_cell}, seed={args.seed})...")
    items, answers = harness.make_synth_split(n_per_cell=args.n_per_cell, seed=args.seed)

    B = Baseline()
    base_fn = lambda pe: dict(theta=(p := B.predict(pe["didv"], pe["gate"]))["theta"], eps=p["eps"], w0w1=p["w0w1"])
    _eval_and_report("Baseline", items, answers, base_fn)

    matcher = CascadeMatcher()
    _eval_and_report("ch_team.inference (axis-marginalized)", items, answers, predict, matcher_infer=matcher.infer)


if __name__ == "__main__":
    main()

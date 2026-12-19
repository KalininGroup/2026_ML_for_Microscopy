"""Replay every policy on the stress-test twin and score it against truth.

Usage::

    python -m holotrust.evaluate --split validation --scenes 140
    python -m holotrust.evaluate --split test --scenes 350   # once, frozen

Truth is read only after each policy has chosen its stopping point.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import t as student_t

from holo_challenge.core import estimate, measurement, metrics
from .decide import FROZEN, analyse_pair, combined_maps, decide, replay
from .refcheck import reference_check
from .twin import scene_plan, simulate_fresh_references, simulate_scene

TOL = 0.03
STARTER_LOOKS = (4, 8, 16)


def _map_metrics(phase, truth):
    m = metrics(phase, truth)
    return {"phase_rmse_rad": m["phase_rmse_rad"], "gradient_rmse_rad_per_pixel": m["gradient_rmse_rad_per_pixel"]}


def _pixel_coverage(phase, phase_sd, grad_sd, truth):
    inner = (slice(8, -8), slice(8, -8))
    err = phase - truth
    err = err - err[inner].mean()
    cov_phase = float(np.mean(np.abs(err[inner]) <= 1.96 * phase_sd[inner]))
    py, px = np.gradient(phase)
    ty, tx = np.gradient(truth)
    gerr = np.hypot(py - ty, px - tx)
    # grad_sd is the RMS vector error; for an isotropic Gaussian error the 95%
    # radius is sqrt(chi2_2(0.95)/2) * rms = 1.73 * rms.
    cov_grad = float(np.mean(gerr[inner] <= 1.731 * grad_sd[inner]))
    return cov_phase, cov_grad, float(np.median(phase_sd[inner])), float(np.median(grad_sd[inner]))


def run_scene(item, params=FROZEN, keep_maps=False):
    objects, references, truth, info = simulate_scene(
        item["seed"], counts=item["counts"], visibility=item["visibility"], fault=item["fault"]
    )
    records = [analyse_pair(o, r, seed=item["seed"] * 100 + i) for i, (o, r) in enumerate(zip(objects, references))]
    truth_value = measurement(truth)  # evaluator only, used after decisions
    base = {k: item[k] for k in ("scene", "seed", "fault", "counts", "visibility")}
    base["fixable"] = info["fixable"]
    rows = []

    # Starter controls and quality gate, exactly as in holo_challenge.demo.
    phases = [r.phase for r in records]
    vis = [r.visibility for r in records]
    values = np.array([r.value for r in records])

    def starter_policy(planned_looks, futility):
        """Starter gate; optionally unadjusted looks and/or a projected-final-
        width futility stop (review baseline: stop when the t interval
        projected to 16 pairs with the current repeat sd still exceeds tol)."""
        est = {n: estimate(phases[:n], vis[:n], planned_looks=planned_looks) for n in STARTER_LOOKS}
        for n in STARTER_LOOKS:
            e = dict(est[n])
            if e["decision"] == "invalid":
                return n, e, "weak_sideband"
            if e["decision"] == "accept":
                return n, e, "width_threshold"
            if futility and n < STARTER_LOOKS[-1]:
                s = np.std(values[:n], ddof=1)
                proj = student_t.ppf(1 - 0.05 / (2 * planned_looks), STARTER_LOOKS[-1] - 1) * s / np.sqrt(STARTER_LOOKS[-1])
                if proj > TOL:
                    e["decision"] = "invalid"
                    return n, e, "futility_projected_width"
        e = dict(est[STARTER_LOOKS[-1]])
        e["decision"] = "invalid"
        return STARTER_LOOKS[-1], e, "precision_budget_exhausted"

    est = {n: estimate(phases[:n], vis[:n], planned_looks=len(STARTER_LOOKS)) for n in STARTER_LOOKS}
    starter_rows = [("always_4", 4, dict(est[4], decision="accept"), "fixed_control"),
                    ("always_16", 16, dict(est[16], decision="accept"), "fixed_control")]
    for name, L, fut in (("quality_gate", 3, False), ("gate_unadjusted", 1, False),
                         ("gate_futility", 3, True), ("gate_unadjusted_futility", 1, True)):
        n, e, reason = starter_policy(L, fut)
        starter_rows.append((name, n, e, reason))
    for policy, n, e, reason in starter_rows:
        rows.append(
            {
                **base,
                "policy": policy,
                "decision": e["decision"],
                "reason": reason,
                "pairs": n,
                "total_frames": 2 * n,
                "estimate_rad": e["estimate_rad"],
                "half_width_rad": e["half_width_rad"],
                "lower_rad": e["lower_rad"],
                "upper_rad": e["upper_rad"],
                **_map_metrics(np.mean(phases[:n], axis=0), truth),
            }
        )

    history = None
    for policy, variant in (("holotrust", params),
                            ("holotrust_bonferroni_looks", {**params, "bonferroni_looks": True}),
                            ("holotrust_no_forecast_stop", {**params, "forecast_stop": False})):
        final, hist = replay(records, params=variant)
        if policy == "holotrust":
            history = hist
        n = final["pairs"]
        phase, phase_sd, grad_sd = combined_maps(records[:n])
        cov_p, cov_g, med_psd, med_gsd = _pixel_coverage(phase, phase_sd, grad_sd, truth)
        rows.append(
            {
                **base,
                "policy": policy,
                "decision": final["decision"],
                "reason": final["reason"],
                "pairs": n,
                "total_frames": 2 * n,
                "estimate_rad": final["estimate_rad"],
                "half_width_rad": final["half_width_rad"],
                "lower_rad": final["lower_rad"],
                "upper_rad": final["upper_rad"],
                "forecast_pairs_at_first_look": hist[0]["forecast_pairs"],
                "sideband_snr": final["sideband_snr"],
                "birge": final["birge"],
                "p_trend": final["p_trend"],
                "p_step": final["p_step"],
                "pixel_phase_coverage": cov_p,
                "pixel_gradient_coverage": cov_g,
                "median_phase_sd_rad": med_psd,
                "median_gradient_sd_rad_per_px": med_gsd,
                **_map_metrics(phase, truth),
            }
        )
    holo_index = next(i for i, r in enumerate(rows) if r["policy"] == "holotrust")

    # Post-review P1: verify the reference before accepting (k fresh frames
    # charged only when a policy would accept). Rule declared in refcheck.py.
    # Applied identically to HoloTrust and to the starter-gate baselines, so
    # the comparison is matched (the check is policy-agnostic).
    rc = None
    for src in ("holotrust", "quality_gate", "gate_unadjusted_futility"):
        row = dict(next(r for r in rows if r["policy"] == src))
        row["policy"] = "holotrust_refcheck" if src == "holotrust" else f"{src}_refcheck"
        if row["decision"] == "accept":
            if rc is None:
                fresh = simulate_fresh_references(item["seed"], counts=item["counts"], visibility=item["visibility"], fault=item["fault"])
                rc = reference_check(references, fresh, seed=item["seed"] * 100 + 50)
            row["total_frames"] += rc["extra_frames"]
            row["refcheck_z"] = rc.get("z")
            if rc["flag"]:
                row["decision"], row["reason"] = "invalid", "reference_inconsistent"
        rows.append(row)

    # Fixed-n calibration: does each reported interval describe the error?
    cal = {}
    for n in (4, 8, 16):
        d = decide(records[:n], params=params)
        e = est[n] if n in est else estimate(phases[:n], vis[:n], planned_looks=len(STARTER_LOOKS))
        cal[f"cal_n{n}_budget_half"] = d["half_width_rad"]
        cal[f"cal_n{n}_budget_cover"] = bool(abs(d["estimate_rad"] - truth_value) <= d["half_width_rad"])
        cal[f"cal_n{n}_t_half"] = e["half_width_rad"]
        cal[f"cal_n{n}_t_cover"] = bool(abs(e["estimate_rad"] - truth_value) <= e["half_width_rad"])
    rows[holo_index].update(cal)
    for r in rows:
        r["truth_rad"] = truth_value
        r["abs_error_rad"] = abs(r["estimate_rad"] - truth_value)
        r["interval_covers_truth"] = bool(r["lower_rad"] <= truth_value <= r["upper_rad"])
        r["accepted"] = r["decision"] == "accept"
        r["wrong_accept"] = bool(r["accepted"] and r["abs_error_rad"] > TOL)
        r["good_accept"] = bool(r["accepted"] and r["abs_error_rad"] <= TOL)
    if keep_maps:
        return rows, {"records": records, "truth": truth, "history": history, "objects": objects, "references": references}
    return rows


POLICIES = (
    "always_4",
    "always_16",
    "quality_gate",
    "gate_unadjusted",
    "gate_futility",
    "gate_unadjusted_futility",
    "holotrust",
    "holotrust_bonferroni_looks",
    "holotrust_no_forecast_stop",
    "holotrust_refcheck",
    "quality_gate_refcheck",
    "gate_unadjusted_futility_refcheck",
)


def summarise(df):
    out = {}
    for policy in POLICIES:
        d = df[df.policy == policy]
        acc = d[d.accepted]
        out[policy] = {
            "scenes": int(len(d)),
            "accepted_fraction": float(d.accepted.mean()),
            "good_accept_fraction": float(d.good_accept.mean()),
            "wrong_accepts": int(d.wrong_accept.sum()),
            "wrong_accept_fraction_all": float(d.wrong_accept.mean()),
            "wrong_accept_fraction_accepted": float(acc.wrong_accept.mean()) if len(acc) else None,
            "accepted_mae_rad": float(acc.abs_error_rad.mean()) if len(acc) else None,
            "accepted_phase_rmse_rad": float(acc.phase_rmse_rad.mean()) if len(acc) else None,
            "accepted_gradient_rmse": float(acc.gradient_rmse_rad_per_pixel.mean()) if len(acc) else None,
            "interval_coverage_all": float(d.interval_covers_truth.mean()),
            "interval_coverage_accepted": float(acc.interval_covers_truth.mean()) if len(acc) else None,
            "accepted_pixel_phase_coverage": float(acc.pixel_phase_coverage.median()) if len(acc) and "pixel_phase_coverage" in acc and acc.pixel_phase_coverage.notna().any() else None,
            "accepted_pixel_gradient_coverage": float(acc.pixel_gradient_coverage.median()) if len(acc) and "pixel_gradient_coverage" in acc and acc.pixel_gradient_coverage.notna().any() else None,
            "accepted_interval_coverage_excl_reference_bias": float(acc[acc.fault != "reference_bias"].interval_covers_truth.mean()) if len(acc[acc.fault != "reference_bias"]) else None,
            "accepted_interval_coverage_fixable": float(acc[acc.fixable].interval_covers_truth.mean()) if len(acc[acc.fixable]) else None,
            "good_accepts": int(d.good_accept.sum()),
            "accepted": int(d.accepted.sum()),
            "median_half_width_accepted": float(acc.half_width_rad.median()) if len(acc) else None,
            "mean_total_frames": float(d.total_frames.mean()),
            "frames_per_good_accept": float(d.total_frames.sum() / max(1, d.good_accept.sum())),
            "frames_spent_on_non_accepted": float(d[~d.accepted].total_frames.sum()),
        }
    return out


def by_fault(df):
    g = df.groupby(["fault", "policy"])
    t = g.agg(
        scenes=("scene", "size"),
        accepted=("accepted", "mean"),
        good_accept=("good_accept", "mean"),
        wrong_accepts=("wrong_accept", "sum"),
        frames=("total_frames", "mean"),
    ).reset_index()
    return t


def bootstrap_ci(df, stat, n=2000, seed=0):
    """Scene-level bootstrap 95% CI: all policies of a resampled scene stay together."""
    rng = np.random.default_rng(seed)
    groups = {s: g for s, g in df.groupby("scene")}
    keys = list(groups)
    vals = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        vals.append(stat(pd.concat([groups[keys[i]] for i in pick])))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["validation", "test"], default="validation")
    ap.add_argument("--scenes", type=int, default=140)
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    plan = scene_plan(args.split, args.scenes)
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.map(run_scene, plan, chunksize=2) for r in rs]
    df = pd.DataFrame(rows)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.split}_rows.csv", index=False)
    summ = summarise(df)
    summ["_params"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in FROZEN.items()}
    (out / f"{args.split}_summary.json").write_text(json.dumps(summ, indent=2))
    by_fault(df).to_csv(out / f"{args.split}_by_fault.csv", index=False)
    print(json.dumps(summ, indent=2))
    print(by_fault(df).to_string())


if __name__ == "__main__":
    main()

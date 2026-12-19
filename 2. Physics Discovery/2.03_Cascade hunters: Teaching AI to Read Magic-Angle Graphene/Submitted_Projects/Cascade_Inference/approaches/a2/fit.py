"""Deterministic timing/parity check and temperature fitting on training(0..479).

Stages:
  --mode parity : Run training(0..11) for timing estimates and Baseline top-1 parity.
  --mode fit    : Run training(0..479) to fit linear and profiled temperatures,
                  fit-set constant confidence reference, equal-ratio prior sensitivity
                  temperature, and RMS sigma non-degeneracy checks.

Never touches reserved diagnostics (480..719) or tuning/dev/holdout splits.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cascade_hunters as ch
from cascade_hunters.baseline import Baseline
from cascade_hunters.score import score as official_score
import numpy as np

from evaluation.check import REV, sha, verify
from src.synthetic import VERSION, training

try:
    from inference import (
        BETA_BOUNDS,
        GridSpec,
        fit_temperature,
        full_posterior,
        infer_from_scores,
        near_hit_confidence,
        nominal_near_mask,
    )
except ImportError:
    from approaches.a2.inference import (
        BETA_BOUNDS,
        GridSpec,
        fit_temperature,
        full_posterior,
        infer_from_scores,
        near_hit_confidence,
        nominal_near_mask,
    )


def git_rev() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def score_training_range(start: int, stop: int, model: Baseline, grid: GridSpec):
    """Generate and score training(start..stop-1) with exact parity check."""
    n = stop - start
    n_templates = len(grid.names)
    key_to_idx = {
        (round(float(grid.thetas[i]), 6), round(float(grid.epss[i]), 6), round(float(grid.w0w1s[i]), 6)): i
        for i in range(n_templates)
    }
    scores = np.empty((n, n_templates), dtype=np.float64)
    targets = np.empty(n, dtype=np.int64)
    levels = []
    profiles = []
    gen_times = []
    score_times = []
    parity_mismatches = 0

    for offset, idx in enumerate(range(start, stop)):
        t0 = time.monotonic()
        sample, truth = training(idx)
        t1 = time.monotonic()
        sc = model.scores(sample["didv"], sample["gate"])
        t2 = time.monotonic()
        gen_times.append(t1 - t0)
        score_times.append(t2 - t1)

        r = np.array([float(sc[name]) for name in grid.names], dtype=np.float64)
        scores[offset] = r

        tkey = (round(float(truth["theta"]), 6), round(float(truth["eps"]), 6), round(float(truth["w0w1"]), 6))
        targets[offset] = key_to_idx[tkey]
        levels.append(str(truth["level"]))
        profiles.append(str(truth["profile"]))

        # Exact parity check against Baseline.predict on every case
        best_name = max(sc, key=sc.get)
        row_base = next(row for row in model.index if row["name"] == best_name)
        pred_w1 = infer_from_scores(r, grid, decision="window", weighting="exp", k=1, beta=10.0)
        if (pred_w1["theta"] != float(row_base["theta"])
                or pred_w1["eps"] != float(row_base["eps"])
                or pred_w1["w0w1"] != float(row_base["w0w1"])):
            parity_mismatches += 1

    return {
        "scores": scores,
        "targets": targets,
        "levels": levels,
        "profiles": profiles,
        "gen_seconds": float(sum(gen_times)),
        "score_seconds": float(sum(score_times)),
        "mean_gen_ms": 1000.0 * float(np.mean(gen_times)),
        "mean_score_ms": 1000.0 * float(np.mean(score_times)),
        "parity_mismatches": int(parity_mismatches),
    }


def evaluate_rows(rows: list[dict], targets: np.ndarray, levels: list[str], grid: GridSpec) -> dict:
    """Score predictions with unmodified official scorer plus exact nominal near-hit rate."""
    ids = [f"train-{i}" for i in range(len(rows))]
    sub = dict(zip(ids, rows))
    ans = {
        ids[i]: {
            "theta": float(grid.thetas[targets[i]]),
            "eps": float(grid.epss[targets[i]]),
            "w0w1": float(grid.w0w1s[targets[i]]),
            "level": levels[i],
        }
        for i in range(len(rows))
    }
    metrics = official_score(sub, ans)
    nom_hits = [
        bool(nominal_near_mask(rows[i]["theta"], rows[i]["eps"], rows[i]["w0w1"], grid)[targets[i]])
        for i in range(len(rows))
    ]
    metrics["nominal_near_pooled"] = float(np.mean(nom_hits))
    metrics["nominal_near_count"] = int(sum(nom_hits))
    return metrics


def run_parity(out_path: Path):
    t_start = time.monotonic()
    started = datetime.now(timezone.utc).isoformat()
    root = verify("theory")
    t_b0 = time.monotonic()
    model = Baseline()
    t_b1 = time.monotonic()
    grid = GridSpec.from_index(model.index)

    res = score_training_range(0, 12, model, grid)
    elapsed = time.monotonic() - t_start
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # Extrapolated wall-time estimates (in seconds)
    init_s = t_b1 - t_b0
    per_gen_s = res["gen_seconds"] / 12.0
    per_score_s = res["score_seconds"] / 12.0
    est = {
        "baseline_init_seconds": init_s,
        "est_fit_480_seconds": init_s + 480 * (per_gen_s + per_score_s),
        "est_diag_240_seconds": init_s + 240 * (per_gen_s + per_score_s),
        "est_tune_60_single_run_seconds": init_s + 60 * (per_gen_s + per_score_s) + 2.0,
        "est_tune_9_looks_seconds": 9 * (init_s + 60 * (per_gen_s + per_score_s) + 2.0),
        "est_holdout_240_predict_only_seconds": init_s + 240 * per_score_s,
    }
    summary = {
        "mode": "parity",
        "started_utc": started,
        "revision": git_rev(),
        "dataset": REV,
        "protocol": VERSION,
        "lock_sha256": sha(Path("uv.lock")),
        "data_root": str(root),
        "split": "train",
        "index_range": [0, 11],
        "n_cases": 12,
        "parity_mismatches": res["parity_mismatches"],
        "mean_gen_ms": res["mean_gen_ms"],
        "mean_score_ms": res["mean_score_ms"],
        "gen_seconds": res["gen_seconds"],
        "score_seconds": res["score_seconds"],
        "total_seconds": elapsed,
        "max_rss_mb": rss_mb,
        "estimates": est,
        "status": "complete" if res["parity_mismatches"] == 0 else "failed",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if res["parity_mismatches"] != 0:
        sys.exit(1)


def run_fit(out_dir: Path):
    t_start = time.monotonic()
    started = datetime.now(timezone.utc).isoformat()
    root = verify("theory")
    t_b0 = time.monotonic()
    model = Baseline()
    t_b1 = time.monotonic()
    grid = GridSpec.from_index(model.index)

    res = score_training_range(0, 480, model, grid)
    if res["parity_mismatches"] != 0:
        raise RuntimeError(f"Baseline parity failed on {res['parity_mismatches']} cases!")

    scores = res["scores"]
    targets = res["targets"]
    levels = res["levels"]
    profiles = res["profiles"]

    # Fit temperatures on full 86-way generating-template NLL over 0..479
    fit_lin = fit_temperature(scores, targets, family="linear", prior_mode="uniform",
                              w0w1s=grid.w0w1s, bounds=BETA_BOUNDS)
    fit_prof = fit_temperature(scores, targets, family="profile", prior_mode="uniform",
                               w0w1s=grid.w0w1s, bounds=BETA_BOUNDS)
    fit_eq = fit_temperature(scores, targets, family="linear", prior_mode="equal_ratio",
                             w0w1s=grid.w0w1s, bounds=BETA_BOUNDS)

    beta_lin = fit_lin["beta"]
    beta_prof = fit_prof["beta"]
    beta_eq = fit_eq["beta"]

    # Evaluate primary & probabilistic variants on fit set (0..479) for constant reference
    # and RMS sigma non-degeneracy check (no tuning or post-hoc rescaling).
    variants = {
        "baseline": dict(decision="window", weighting="exp", k=1, beta=0.0, family="linear", emit_sigma=False),
        "window5": dict(decision="window", weighting="exp", k=5, beta=beta_lin, family="linear", emit_sigma=True),
        "uniform5": dict(decision="vote", weighting="uniform", k=5, beta=0.0, family="linear", emit_sigma=False),
        "proportional5": dict(decision="vote", weighting="proportional", k=5, beta=0.0, family="linear", emit_sigma=False),
        "vote5": dict(decision="vote", weighting="exp", k=5, beta=beta_lin, family="linear", emit_sigma=True),
        "window2": dict(decision="window", weighting="exp", k=2, beta=beta_lin, family="linear", emit_sigma=True),
        "window3": dict(decision="window", weighting="exp", k=3, beta=beta_lin, family="linear", emit_sigma=True),
        "window86": dict(decision="window", weighting="exp", k=86, beta=beta_lin, family="linear", emit_sigma=True),
        "profile5": dict(decision="window", weighting="exp", k=5, beta=beta_prof, family="profile", emit_sigma=True),
        "window5_eqratio": dict(decision="window", weighting="exp", k=5, beta=beta_eq, family="linear",
                                prior_mode="equal_ratio", emit_sigma=True),
    }

    fit_metrics = {}
    sigma_diagnostics = {}
    for vname, params in variants.items():
        rows = [infer_from_scores(scores[i], grid, **params) for i in range(len(targets))]
        fit_metrics[vname] = evaluate_rows(rows, targets, levels, grid)
        if params.get("emit_sigma"):
            ts = np.array([r["theta_sigma"] for r in rows])
            es = np.array([r["eps_sigma"] for r in rows])
            ws = np.array([r["w0w1_sigma"] for r in rows])
            fam = params["family"]
            pm = params.get("prior_mode", "uniform")
            bval = params["beta"]
            confs = np.array([
                near_hit_confidence(rows[i]["theta"], rows[i]["eps"], rows[i]["w0w1"],
                                    full_posterior(scores[i], beta=bval, family=fam,
                                                   prior_mode=pm, w0w1s=grid.w0w1s),
                                    grid)
                for i in range(len(targets))
            ])
            sigma_diagnostics[vname] = {
                "theta_sigma_median": float(np.median(ts)),
                "theta_sigma_mean": float(np.mean(ts)),
                "theta_sigma_min": float(np.min(ts)),
                "theta_sigma_max": float(np.max(ts)),
                "eps_sigma_median": float(np.median(es)),
                "eps_sigma_mean": float(np.mean(es)),
                "eps_sigma_min": float(np.min(es)),
                "eps_sigma_max": float(np.max(es)),
                "w0w1_sigma_median": float(np.median(ws)),
                "w0w1_sigma_mean": float(np.mean(ws)),
                "non_degenerate": bool(np.median(ts) > 0.0 and np.median(es) > 0.0),
                "mean_near_hit_confidence": float(np.mean(confs)),
            }

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "train_0_479_scores.npz"
    np.savez(
        npz_path,
        scores=scores,
        targets=targets,
        levels=np.array(levels),
        profiles=np.array(profiles),
        names=np.array(grid.names),
    )
    npz_sha = sha(npz_path)

    elapsed = time.monotonic() - t_start
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = {
        "mode": "fit",
        "started_utc": started,
        "revision": git_rev(),
        "dataset": REV,
        "protocol": VERSION,
        "lock_sha256": sha(Path("uv.lock")),
        "data_root": str(root),
        "split": "train",
        "index_range": [0, 479],
        "n_cases": 480,
        "distinct_targets": int(len(set(targets.tolist()))),
        "level_counts": {lv: levels.count(lv) for lv in sorted(set(levels))},
        "profile_counts": {pr: profiles.count(pr) for pr in sorted(set(profiles))},
        "parity_mismatches": res["parity_mismatches"],
        "baseline_init_seconds": t_b1 - t_b0,
        "gen_seconds": res["gen_seconds"],
        "score_seconds": res["score_seconds"],
        "mean_gen_ms": res["mean_gen_ms"],
        "mean_score_ms": res["mean_score_ms"],
        "total_seconds": elapsed,
        "max_rss_mb": rss_mb,
        "fits": {
            "linear_uniform": fit_lin,
            "profile_uniform": fit_prof,
            "linear_equal_ratio": fit_eq,
        },
        "constant_confidence_reference": {
            "window5_nominal_near_rate": fit_metrics["window5"]["nominal_near_pooled"],
            "window5_nominal_near_count": fit_metrics["window5"]["nominal_near_count"],
            "window5_weighted_overall": fit_metrics["window5"]["overall"],
            "n_fit": 480,
        },
        "sigma_diagnostics_fit": sigma_diagnostics,
        "fit_set_metrics": fit_metrics,
        "artifacts": {
            "train_0_479_scores.npz": npz_sha,
        },
        "status": "complete",
    }
    summary_path = out_dir / "fit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    summary_sha = sha(summary_path)
    print(f"Wrote {summary_path} (sha256={summary_sha})")
    print(f"Wrote {npz_path} (sha256={npz_sha})")
    print(f"beta_lin={beta_lin:.10f} (boundary={fit_lin['boundary']}, nll={fit_lin['nll']:.6f}, grad={fit_lin['grad_at_opt']:.3e})")
    print(f"beta_prof={beta_prof:.10f} (boundary={fit_prof['boundary']}, nll={fit_prof['nll']:.6f}, grad={fit_prof['grad_at_opt']:.3e})")
    print(f"beta_eq={beta_eq:.10f} (boundary={fit_eq['boundary']}, nll={fit_eq['nll']:.6f}, grad={fit_eq['grad_at_opt']:.3e})")
    print(f"window5 constant confidence ref (0..479): {fit_metrics['window5']['nominal_near_pooled']:.6f} ({fit_metrics['window5']['nominal_near_count']}/480)")
    print(f"Total seconds: {elapsed:.2f}s, max RSS: {rss_mb:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["parity", "fit"], required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/a2"))
    args = ap.parse_args()
    if args.mode == "parity":
        run_parity(args.out_dir / "parity_0_11.json")
    else:
        run_fit(args.out_dir)


if __name__ == "__main__":
    main()

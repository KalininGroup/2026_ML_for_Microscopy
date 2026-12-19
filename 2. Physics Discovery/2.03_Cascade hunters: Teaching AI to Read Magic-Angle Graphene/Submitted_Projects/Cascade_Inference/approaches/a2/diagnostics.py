"""Reserved training diagnostic pass on training(480..719).

Run ONCE after fitting temperatures on training(0..479) and locking all variants.
No refitting, tuning, endpoint changes, or candidate ranking here.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import resource
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cascade_hunters.baseline import Baseline
from cascade_hunters.score import score as official_score
import numpy as np

from evaluation.check import REV, sha, verify
from src.synthetic import VERSION, training

try:
    from inference import (
        GridSpec,
        action_rms_sigmas,
        full_posterior,
        infer_from_scores,
        near_hit_confidence,
        nominal_near_mask,
        prior_masses,
        score_transform,
        top_k_indices,
    )
except ImportError:
    from approaches.a2.inference import (
        GridSpec,
        action_rms_sigmas,
        full_posterior,
        infer_from_scores,
        near_hit_confidence,
        nominal_near_mask,
        prior_masses,
        score_transform,
        top_k_indices,
    )

LEVEL_ORDER = ("easy", "medium", "hard")
LEVEL_WEIGHTS = {"easy": 1.0, "medium": 2.0, "hard": 3.0}
PROFILE_ORDER = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")
RATIOS = (0.7, 0.8, 0.9)
BOOTSTRAP_SEED = 20261217
BOOTSTRAP_REPS = 10000


def git_rev() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def score_diag_range(start: int, stop: int, model: Baseline, grid: GridSpec):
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
    parity_mismatches = 0
    t_gen = 0.0
    t_score = 0.0

    for offset, idx in enumerate(range(start, stop)):
        t0 = time.monotonic()
        sample, truth = training(idx)
        t1 = time.monotonic()
        sc = model.scores(sample["didv"], sample["gate"])
        t2 = time.monotonic()
        t_gen += t1 - t0
        t_score += t2 - t1

        r = np.array([float(sc[name]) for name in grid.names], dtype=np.float64)
        scores[offset] = r
        tkey = (round(float(truth["theta"]), 6), round(float(truth["eps"]), 6), round(float(truth["w0w1"]), 6))
        targets[offset] = key_to_idx[tkey]
        levels.append(str(truth["level"]))
        profiles.append(str(truth["profile"]))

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
        "gen_seconds": t_gen,
        "score_seconds": t_score,
        "parity_mismatches": parity_mismatches,
    }


def evaluate_predictions(rows: list[dict], targets: np.ndarray, levels: list[str], grid: GridSpec):
    ids = [f"diag-{i}" for i in range(len(rows))]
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
    # Per-case official exact & near flags (matching score.py tolerances) and nominal near flags
    exact_flags = np.zeros(len(rows), dtype=np.int8)
    official_near_flags = np.zeros(len(rows), dtype=np.int8)
    nominal_near_flags = np.zeros(len(rows), dtype=np.int8)
    off_grid_flags = np.zeros(len(rows), dtype=np.int8)
    for i, r in enumerate(rows):
        ti = targets[i]
        dt = abs(r["theta"] - float(grid.thetas[ti]))
        de = abs(r["eps"] - float(grid.epss[ti]))
        same_w = abs(r["w0w1"] - float(grid.w0w1s[ti])) < 1e-6
        exact_flags[i] = int(dt < 1e-6 and de < 1e-6 and same_w)
        official_near_flags[i] = int(dt <= 0.021 and de <= 1.0001 and same_w)
        nominal_near_flags[i] = int(nominal_near_mask(r["theta"], r["eps"], r["w0w1"], grid)[ti])
        on_grid = np.any(
            (np.abs(r["theta"] - grid.thetas) < 1e-9)
            & (np.abs(r["eps"] - grid.epss) < 1e-9)
            & (np.abs(r["w0w1"] - grid.w0w1s) < 1e-9)
        )
        off_grid_flags[i] = int(not on_grid)

    metrics["pooled_exact_count"] = int(exact_flags.sum())
    metrics["pooled_near_count"] = int(official_near_flags.sum())
    metrics["nominal_near_count"] = int(nominal_near_flags.sum())
    metrics["nominal_near_pooled"] = float(nominal_near_flags.mean())
    metrics["off_grid_count"] = int(off_grid_flags.sum())
    metrics["off_grid_rate"] = float(off_grid_flags.mean())
    return metrics, exact_flags, official_near_flags, nominal_near_flags


def paired_weighted_bootstrap(near_a: np.ndarray, near_b: np.ndarray, levels: list[str],
                              seed: int = BOOTSTRAP_SEED, reps: int = BOOTSTRAP_REPS) -> dict:
    """Stratified within-level paired bootstrap for weighted near-hit difference S(a) - S(b)."""
    rng = np.random.default_rng(seed)
    idx_by_level = {lv: np.array([i for i, x in enumerate(levels) if x == lv], dtype=np.int64)
                    for lv in LEVEL_ORDER}
    point_a = sum(LEVEL_WEIGHTS[lv] * float(near_a[idx_by_level[lv]].mean()) for lv in LEVEL_ORDER) / 6.0
    point_b = sum(LEVEL_WEIGHTS[lv] * float(near_b[idx_by_level[lv]].mean()) for lv in LEVEL_ORDER) / 6.0
    point_diff = point_a - point_b

    diffs = np.zeros(reps, dtype=np.float64)
    for lv in LEVEL_ORDER:
        idx = idx_by_level[lv]
        n_lv = len(idx)
        draw = rng.integers(0, n_lv, size=(reps, n_lv))
        da = near_a[idx][draw].mean(axis=1)
        db = near_b[idx][draw].mean(axis=1)
        diffs += (LEVEL_WEIGHTS[lv] / 6.0) * (da - db)

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "point_a": float(point_a),
        "point_b": float(point_b),
        "diff": float(point_diff),
        "diff_pp": float(100.0 * point_diff),
        "ci_2p5": float(ci_lo),
        "ci_97p5": float(ci_hi),
        "ci_2p5_pp": float(100.0 * ci_lo),
        "ci_97p5_pp": float(100.0 * ci_hi),
        "prob_positive": float(np.mean(diffs > 0.0)),
        "seed": int(seed),
        "repetitions": int(reps),
    }


def cluster_triple_bootstrap(near_a: np.ndarray, near_b: np.ndarray,
                             targets: np.ndarray, levels: list[str],
                             seed: int = BOOTSTRAP_SEED, reps: int = BOOTSTRAP_REPS) -> dict:
    """Cluster bootstrap resampling distinct generating triples to assess repeated-triple uncertainty."""
    rng = np.random.default_rng(seed + 1)
    unique_triples = sorted(set(targets.tolist()))
    by_triple = {t: np.where(targets == t)[0] for t in unique_triples}
    n_t = len(unique_triples)
    lv_arr = np.array(levels)
    diffs = []
    for _ in range(reps):
        chosen = rng.integers(0, n_t, size=n_t)
        idxs = np.concatenate([by_triple[unique_triples[c]] for c in chosen])
        sa = 0.0
        sb = 0.0
        wsum = 0.0
        for lv in LEVEL_ORDER:
            m = lv_arr[idxs] == lv
            if np.any(m):
                sa += LEVEL_WEIGHTS[lv] * float(near_a[idxs[m]].mean())
                sb += LEVEL_WEIGHTS[lv] * float(near_b[idxs[m]].mean())
                wsum += LEVEL_WEIGHTS[lv]
        if wsum > 0:
            diffs.append((sa - sb) / wsum)
    diffs_arr = np.array(diffs, dtype=np.float64)
    ci_lo, ci_hi = np.percentile(diffs_arr, [2.5, 97.5])
    return {
        "n_distinct_triples": int(n_t),
        "ci_2p5_pp": float(100.0 * ci_lo),
        "ci_97p5_pp": float(100.0 * ci_hi),
        "seed": int(seed + 1),
        "repetitions": int(len(diffs_arr)),
    }


def paired_scalar_bootstrap(x: np.ndarray, y: np.ndarray,
                            seed: int = BOOTSTRAP_SEED, reps: int = BOOTSTRAP_REPS) -> dict:
    """Paired bootstrap CI for mean(x - y) (e.g., Brier score difference)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    draw = rng.integers(0, n, size=(reps, n))
    means = d[draw].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_x": float(np.mean(x)),
        "mean_y": float(np.mean(y)),
        "diff": float(np.mean(d)),
        "ci_2p5": float(lo),
        "ci_97p5": float(hi),
        "seed": int(seed),
        "repetitions": int(reps),
    }


def reliability_bins(conf: np.ndarray, hits: np.ndarray) -> list[dict]:
    """Five fixed equal-width bins [0,0.2), [0.2,0.4), [0.4,0.6), [0.6,0.8), [0.8,1.0]."""
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    out = []
    for b in range(5):
        lo, hi = edges[b], edges[b + 1]
        if b < 4:
            mask = (conf >= lo) & (conf < hi)
        else:
            mask = (conf >= lo) & (conf <= hi + 1e-12)
        cnt = int(mask.sum())
        out.append({
            "bin": f"[{lo:.1f}, {hi:.1f}{']' if b == 4 else ')'}",
            "lo": lo,
            "hi": hi,
            "count": cnt,
            "sparse": bool(cnt < 10),
            "mean_conf": float(conf[mask].mean()) if cnt > 0 else None,
            "near_hit_rate": float(hits[mask].mean()) if cnt > 0 else None,
            "error_rate": float(1.0 - hits[mask].mean()) if cnt > 0 else None,
        })
    return out


def ratio_confusion_matrix(rows: list[dict], targets: np.ndarray, grid: GridSpec) -> dict:
    mat = {str(wt): {str(wp): 0 for wp in RATIOS} for wt in RATIOS}
    correct = 0
    for i, r in enumerate(rows):
        wt = round(float(grid.w0w1s[targets[i]]), 1)
        wp = round(float(r["w0w1"]), 1)
        mat[str(wt)][str(wp)] += 1
        if wt == wp:
            correct += 1
    return {"matrix_true_by_pred": mat, "accuracy": float(correct / len(rows)), "correct": int(correct)}


def compute_oracle_diagnostics(scores: np.ndarray, targets: np.ndarray,
                               levels: list[str], profiles: list[str], grid: GridSpec) -> dict:
    n = len(targets)
    ks = [1, 2, 3, 5, 10]
    ranked = [top_k_indices(scores[i], 10) for i in range(n)]
    top1 = np.array([rk[0] for rk in ranked], dtype=np.int64)
    top1_exact = (top1 == targets)
    top1_near = np.array([grid.H_grid[top1[i], targets[i]] > 0.5 for i in range(n)], dtype=bool)

    by_k = {}
    for k in ks:
        exact_in_k = np.array([int(targets[i]) in ranked[i][:k] for i in range(n)], dtype=bool)
        near_in_k = np.array([any(grid.H_grid[j, targets[i]] > 0.5 for j in ranked[i][:k]) for i in range(n)],
                             dtype=bool)
        recov_exact = (~top1_exact) & exact_in_k
        recov_near = (~top1_near) & near_in_k

        by_level = {}
        for lv in LEVEL_ORDER:
            m = np.array([x == lv for x in levels], dtype=bool)
            by_level[lv] = {
                "n": int(m.sum()),
                "exact_recall": float(exact_in_k[m].mean()),
                "near_recall": float(near_in_k[m].mean()),
                "top1_exact_misses": int((~top1_exact[m]).sum()),
                "recoverable_exact_misses": int(recov_exact[m].sum()),
                "top1_near_misses": int((~top1_near[m]).sum()),
                "recoverable_near_misses": int(recov_near[m].sum()),
            }
        by_profile = {}
        for pr in PROFILE_ORDER:
            m = np.array([x == pr for x in profiles], dtype=bool)
            by_profile[pr] = {
                "n": int(m.sum()),
                "exact_recall": float(exact_in_k[m].mean()),
                "near_recall": float(near_in_k[m].mean()),
                "top1_exact_misses": int((~top1_exact[m]).sum()),
                "recoverable_exact_misses": int(recov_exact[m].sum()),
                "top1_near_misses": int((~top1_near[m]).sum()),
                "recoverable_near_misses": int(recov_near[m].sum()),
            }

        weighted_near_oracle = sum(LEVEL_WEIGHTS[lv] * by_level[lv]["near_recall"] for lv in LEVEL_ORDER) / 6.0
        by_k[str(k)] = {
            "exact_recall": float(exact_in_k.mean()),
            "exact_count": int(exact_in_k.sum()),
            "near_recall": float(near_in_k.mean()),
            "near_count": int(near_in_k.sum()),
            "weighted_near_oracle": float(weighted_near_oracle),
            "top1_exact_misses": int((~top1_exact).sum()),
            "recoverable_exact_misses": int(recov_exact.sum()),
            "top1_near_misses": int((~top1_near).sum()),
            "recoverable_near_misses": int(recov_near.sum()),
            "by_level": by_level,
            "by_profile": by_profile,
        }
    return {
        "note": "Oracle bounds selection from the top-K templates only; it does not bound weighted means or decisions over all 86 actions.",
        "by_k": by_k,
    }


def compute_shift_decomposition(rows_var: list[dict], rows_base: list[dict],
                                exact_var: np.ndarray, exact_base: np.ndarray,
                                near_var: np.ndarray, near_base: np.ndarray,
                                grid: GridSpec) -> dict:
    """Separate coverage-preserving shifts from truth-trading shifts relative to top-1."""
    n = len(rows_var)
    changed = 0
    cov_preserving = 0
    truth_trading = 0
    stats = {
        "all": dict(n=0, near_wins=0, near_losses=0, exact_gained=0, exact_sacrificed=0),
        "coverage_preserving": dict(n=0, near_wins=0, near_losses=0, exact_gained=0, exact_sacrificed=0),
        "truth_trading": dict(n=0, near_wins=0, near_losses=0, exact_gained=0, exact_sacrificed=0),
    }
    for i in range(n):
        rv, rb = rows_var[i], rows_base[i]
        same_act = (
            abs(rv["theta"] - rb["theta"]) < 1e-12
            and abs(rv["eps"] - rb["eps"]) < 1e-12
            and abs(rv["w0w1"] - rb["w0w1"]) < 1e-12
        )
        if same_act:
            continue
        changed += 1
        h_v = nominal_near_mask(rv["theta"], rv["eps"], rv["w0w1"], grid)
        h_b = nominal_near_mask(rb["theta"], rb["eps"], rb["w0w1"], grid)
        preserves_all = bool(np.all(h_v >= h_b))
        cat = "coverage_preserving" if preserves_all else "truth_trading"
        if preserves_all:
            cov_preserving += 1
        else:
            truth_trading += 1
        nw = int(near_var[i] == 1 and near_base[i] == 0)
        nl = int(near_var[i] == 0 and near_base[i] == 1)
        eg = int(exact_var[i] == 1 and exact_base[i] == 0)
        es = int(exact_var[i] == 0 and exact_base[i] == 1)
        for key in ("all", cat):
            stats[key]["n"] += 1
            stats[key]["near_wins"] += nw
            stats[key]["near_losses"] += nl
            stats[key]["exact_gained"] += eg
            stats[key]["exact_sacrificed"] += es
    return {
        "n_changed_from_top1": int(changed),
        "rate_changed_from_top1": float(changed / n),
        "n_coverage_preserving": int(cov_preserving),
        "n_truth_trading": int(truth_trading),
        "breakdown": stats,
    }


def compute_subgroup_metrics(exact_flags: np.ndarray, near_flags: np.ndarray,
                             targets: np.ndarray, levels: list[str],
                             profiles: list[str], grid: GridSpec) -> dict:
    """Breakdown by profile, true ratio group, and boundary vs interior truth."""
    # Boundary vs interior on the true generating template within its ratio group:
    # interior means not at min/max theta of that ratio AND not at min/max eps (4 or 10).
    is_interior = np.zeros(len(targets), dtype=bool)
    nbr_sizes = grid.H_grid.sum(axis=1).astype(int)
    max_theta_by_w = {
        round(w, 1): float(grid.thetas[np.abs(grid.w0w1s - w) < 1e-6].max()) for w in RATIOS
    }
    min_theta_by_w = {
        round(w, 1): float(grid.thetas[np.abs(grid.w0w1s - w) < 1e-6].min()) for w in RATIOS
    }
    for i, ti in enumerate(targets):
        w = round(float(grid.w0w1s[ti]), 1)
        th = float(grid.thetas[ti])
        ep = float(grid.epss[ti])
        if (min_theta_by_w[w] + 1e-6 < th < max_theta_by_w[w] - 1e-6) and (4.0 + 1e-6 < ep < 10.0 - 1e-6):
            is_interior[i] = True

    def summ(mask):
        cnt = int(mask.sum())
        return {
            "n": cnt,
            "exact": float(exact_flags[mask].mean()) if cnt else None,
            "near": float(near_flags[mask].mean()) if cnt else None,
            "exact_count": int(exact_flags[mask].sum()),
            "near_count": int(near_flags[mask].sum()),
        }

    out = {
        "by_profile": {pr: summ(np.array([x == pr for x in profiles])) for pr in PROFILE_ORDER},
        "by_true_ratio": {
            str(w): summ(np.abs(grid.w0w1s[targets] - w) < 1e-6) for w in RATIOS
        },
        "boundary_vs_interior": {
            "interior": summ(is_interior),
            "boundary": summ(~is_interior),
        },
        "by_true_nbr_size": {
            str(sz): summ(nbr_sizes[targets] == sz) for sz in sorted(set(nbr_sizes.tolist()))
        },
    }
    return out


def compute_ambiguity_and_false_consensus(scores: np.ndarray, targets: np.ndarray,
                                          levels: list[str], profiles: list[str],
                                          beta_lin: float, grid: GridSpec,
                                          rows_w5: list[dict], near_w5: np.ndarray) -> dict:
    n = len(targets)
    ranked = [top_k_indices(scores[i], 5) for i in range(n)]
    r_sorted = np.sort(scores, axis=1)[:, ::-1]
    gap12 = r_sorted[:, 0] - r_sorted[:, 1]
    top1 = np.array([rk[0] for rk in ranked])
    top1_near = np.array([grid.H_grid[top1[i], targets[i]] > 0.5 for i in range(n)])
    top1_exact = (top1 == targets)

    # Competing modes among top-5: distinct ratios & non-neighbor pairs
    multi_ratio_top5 = np.array([len({round(float(grid.w0w1s[j]), 1) for j in rk}) > 1 for rk in ranked])
    separated_top5 = np.array([
        any(grid.H_grid[a, b] < 0.5 for idx_a, a in enumerate(rk) for b in rk[idx_a + 1:])
        for rk in ranked
    ])

    # Joint theta vs eps ambiguity at fixed ratio when top-1 matches true ratio
    same_w_err_dt = []
    same_w_err_de = []
    post_corrs = []
    post_covs = []
    confs_w5 = np.empty(n, dtype=np.float64)
    for i in range(n):
        q = full_posterior(scores[i], beta=beta_lin, family="linear", w0w1s=grid.w0w1s)
        confs_w5[i] = near_hit_confidence(rows_w5[i]["theta"], rows_w5[i]["eps"], rows_w5[i]["w0w1"], q, grid)
        # Posterior covariance between theta and eps conditioned on predicted ratio
        w_hat = rows_w5[i]["w0w1"]
        mw = np.abs(grid.w0w1s - w_hat) < 1e-6
        qw = q[mw]
        if qw.sum() > 1e-12:
            qw = qw / qw.sum()
            th = grid.thetas[mw]
            ep = grid.epss[mw]
            mt, me = float(np.sum(qw * th)), float(np.sum(qw * ep))
            vt = float(np.sum(qw * (th - mt) ** 2))
            ve = float(np.sum(qw * (ep - me) ** 2))
            cov = float(np.sum(qw * (th - mt) * (ep - me)))
            post_covs.append(cov)
            if vt > 1e-15 and ve > 1e-15:
                post_corrs.append(cov / math.sqrt(vt * ve))
        ti = targets[i]
        if abs(grid.w0w1s[top1[i]] - grid.w0w1s[ti]) < 1e-6 and top1[i] != ti:
            same_w_err_dt.append(float(grid.thetas[top1[i]] - grid.thetas[ti]))
            same_w_err_de.append(float(grid.epss[top1[i]] - grid.epss[ti]))

    same_w_err_corr = None
    if len(same_w_err_dt) >= 3 and np.std(same_w_err_dt) > 0 and np.std(same_w_err_de) > 0:
        same_w_err_corr = float(np.corrcoef(same_w_err_dt, same_w_err_de)[0, 1])

    # False consensus: high confidence (c >= 0.8) yet nominal near-hit FAILED!
    fc_mask = (confs_w5 >= 0.8) & (near_w5 == 0)
    fc_by_profile = {
        pr: {
            "high_conf_n": int(((confs_w5 >= 0.8) & np.array([x == pr for x in profiles])).sum()),
            "false_consensus_n": int((fc_mask & np.array([x == pr for x in profiles])).sum()),
            "total_near_misses": int(((near_w5 == 0) & np.array([x == pr for x in profiles])).sum()),
        }
        for pr in PROFILE_ORDER
    }
    fc_by_level = {
        lv: {
            "high_conf_n": int(((confs_w5 >= 0.8) & np.array([x == lv for x in levels])).sum()),
            "false_consensus_n": int((fc_mask & np.array([x == lv for x in levels])).sum()),
            "total_near_misses": int(((near_w5 == 0) & np.array([x == lv for x in levels])).sum()),
        }
        for lv in LEVEL_ORDER
    }

    return {
        "gap12_overall": {"mean": float(gap12.mean()), "median": float(np.median(gap12)),
                          "q10": float(np.percentile(gap12, 10)), "q90": float(np.percentile(gap12, 90))},
        "gap12_top1_exact": {"mean": float(gap12[top1_exact].mean()), "median": float(np.median(gap12[top1_exact]))},
        "gap12_top1_not_exact": {"mean": float(gap12[~top1_exact].mean()), "median": float(np.median(gap12[~top1_exact]))},
        "gap12_top1_near_hit": {"mean": float(gap12[top1_near].mean()), "median": float(np.median(gap12[top1_near]))},
        "gap12_top1_near_miss": {"mean": float(gap12[~top1_near].mean()), "median": float(np.median(gap12[~top1_near]))},
        "top5_multi_ratio_rate": float(multi_ratio_top5.mean()),
        "top5_multi_ratio_count": int(multi_ratio_top5.sum()),
        "top5_separated_modes_rate": float(separated_top5.mean()),
        "top5_separated_modes_count": int(separated_top5.sum()),
        "same_ratio_top1_errors": {
            "count": int(len(same_w_err_dt)),
            "corr_dtheta_deps": same_w_err_corr,
            "mean_abs_dtheta": float(np.mean(np.abs(same_w_err_dt))) if same_w_err_dt else None,
            "mean_abs_deps": float(np.mean(np.abs(same_w_err_de))) if same_w_err_de else None,
            "dtheta_deps_pairs": [[a, b] for a, b in zip(same_w_err_dt, same_w_err_de)],
        },
        "posterior_theta_eps_cov_within_pred_ratio": {
            "mean_cov": float(np.mean(post_covs)) if post_covs else None,
            "median_cov": float(np.median(post_covs)) if post_covs else None,
            "mean_corr": float(np.mean(post_corrs)) if post_corrs else None,
            "median_corr": float(np.median(post_corrs)) if post_corrs else None,
            "n_nondegenerate": int(len(post_corrs)),
        },
        "false_consensus_window5_conf_ge_0p8": {
            "total_high_conf": int((confs_w5 >= 0.8).sum()),
            "total_false_consensus": int(fc_mask.sum()),
            "rate_among_high_conf": float(fc_mask.sum() / max(1, int((confs_w5 >= 0.8).sum()))),
            "by_profile": fc_by_profile,
            "by_level": fc_by_level,
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-summary", type=Path, default=Path("artifacts/a2/fit_summary.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/a2"))
    args = ap.parse_args()

    t_start = time.monotonic()
    started = datetime.now(timezone.utc).isoformat()
    root = verify("theory")
    fit_summary = json.loads(args.fit_summary.read_text())
    beta_lin = float(fit_summary["fits"]["linear_uniform"]["beta"])
    beta_prof = float(fit_summary["fits"]["profile_uniform"]["beta"])
    beta_eq = float(fit_summary["fits"]["linear_equal_ratio"]["beta"])
    p_ref_w5 = float(fit_summary["constant_confidence_reference"]["window5_nominal_near_rate"])

    model = Baseline()
    grid = GridSpec.from_index(model.index)
    res = score_diag_range(480, 720, model, grid)
    if res["parity_mismatches"] != 0:
        raise RuntimeError(f"Parity mismatch on reserved diagnostics: {res['parity_mismatches']}")

    scores = res["scores"]
    targets = res["targets"]
    levels = res["levels"]
    profiles = res["profiles"]
    n = len(targets)

    # Save raw diagnostic score matrix (gitignored) for reproducible figure regeneration
    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.out_dir / "diag_480_719_scores.npz"
    np.savez(
        npz_path,
        scores=scores,
        targets=targets,
        levels=np.array(levels),
        profiles=np.array(profiles),
        names=np.array(grid.names),
    )
    npz_sha = sha(npz_path)

    # All planned variants + training-only controls (uwindow5, window5_eqratio, vote5_eqratio)
    variants = {
        "baseline": dict(decision="window", weighting="exp", k=1, beta=0.0, family="linear", prior_mode="uniform", emit_sigma=False),
        "window5": dict(decision="window", weighting="exp", k=5, beta=beta_lin, family="linear", prior_mode="uniform", emit_sigma=True),
        "uniform5": dict(decision="vote", weighting="uniform", k=5, beta=0.0, family="linear", prior_mode="uniform", emit_sigma=False),
        "proportional5": dict(decision="vote", weighting="proportional", k=5, beta=0.0, family="linear", prior_mode="uniform", emit_sigma=False),
        "vote5": dict(decision="vote", weighting="exp", k=5, beta=beta_lin, family="linear", prior_mode="uniform", emit_sigma=True),
        "window2": dict(decision="window", weighting="exp", k=2, beta=beta_lin, family="linear", prior_mode="uniform", emit_sigma=True),
        "window3": dict(decision="window", weighting="exp", k=3, beta=beta_lin, family="linear", prior_mode="uniform", emit_sigma=True),
        "window86": dict(decision="window", weighting="exp", k=86, beta=beta_lin, family="linear", prior_mode="uniform", emit_sigma=True),
        "profile5": dict(decision="window", weighting="exp", k=5, beta=beta_prof, family="profile", prior_mode="uniform", emit_sigma=True),
        "uwindow5": dict(decision="window", weighting="uniform", k=5, beta=0.0, family="linear", prior_mode="uniform", emit_sigma=False),
        "window5_eqratio": dict(decision="window", weighting="exp", k=5, beta=beta_eq, family="linear", prior_mode="equal_ratio", emit_sigma=True),
        "vote5_eqratio": dict(decision="vote", weighting="exp", k=5, beta=beta_eq, family="linear", prior_mode="equal_ratio", emit_sigma=True),
    }

    pred_rows = {}
    var_metrics = {}
    exact_map = {}
    off_near_map = {}
    nom_near_map = {}
    ratio_cm = {}
    subgroups = {}
    for vname, params in variants.items():
        rows = [infer_from_scores(scores[i], grid, **params) for i in range(n)]
        pred_rows[vname] = rows
        m, ex, on, nn = evaluate_predictions(rows, targets, levels, grid)
        var_metrics[vname] = m
        exact_map[vname] = ex
        off_near_map[vname] = on
        nom_near_map[vname] = nn
        ratio_cm[vname] = ratio_confusion_matrix(rows, targets, grid)
        subgroups[vname] = compute_subgroup_metrics(ex, nn, targets, levels, profiles, grid)

    # Shift decomposition relative to baseline top-1
    shifts = {
        vname: compute_shift_decomposition(
            pred_rows[vname], pred_rows["baseline"],
            exact_map[vname], exact_map["baseline"],
            nom_near_map[vname], nom_near_map["baseline"],
            grid,
        )
        for vname in variants if vname != "baseline"
    }

    # Paired bootstrap contrasts (seed 20261217, 10,000 reps)
    contrasts_spec = [
        ("window5_vs_baseline", "window5", "baseline"),
        ("uniform5_vs_baseline", "uniform5", "baseline"),
        ("proportional5_vs_baseline", "proportional5", "baseline"),
        ("vote5_vs_baseline", "vote5", "baseline"),
        ("window2_vs_baseline", "window2", "baseline"),
        ("window3_vs_baseline", "window3", "baseline"),
        ("window86_vs_baseline", "window86", "baseline"),
        ("profile5_vs_baseline", "profile5", "baseline"),
        ("uwindow5_vs_baseline", "uwindow5", "baseline"),
        ("window5_eqratio_vs_baseline", "window5_eqratio", "baseline"),
        ("vote5_vs_uniform5", "vote5", "uniform5"),
        ("proportional5_vs_uniform5", "proportional5", "uniform5"),
        ("window5_vs_vote5", "window5", "vote5"),
        ("window5_vs_uwindow5", "window5", "uwindow5"),
        ("window5_vs_window5_eqratio", "window5", "window5_eqratio"),
        ("profile5_vs_window5", "profile5", "window5"),
    ]
    paired_contrasts = {}
    for cname, va, vb in contrasts_spec:
        paired_contrasts[cname] = paired_weighted_bootstrap(off_near_map[va], off_near_map[vb], levels)
        paired_contrasts[cname]["comparison_count"] = len(contrasts_spec)

    # Repeated-triple cluster bootstrap sensitivity for primary contrast
    triple_counts = Counter(targets.tolist())
    primary_triple_cluster = cluster_triple_bootstrap(
        off_near_map["window5"], off_near_map["baseline"], targets, levels
    )

    # Full-86 probabilistic uncertainty & calibration diagnostics (H3)
    prob_models = {
        "linear_uniform": (beta_lin, "linear", "uniform"),
        "profile_uniform": (beta_prof, "profile", "uniform"),
        "linear_equal_ratio": (beta_eq, "linear", "equal_ratio"),
    }
    full_posteriors = {}
    full_nll = {}
    retained_mass = {}
    ratio_prob_stats = {}
    for mname, (bval, fam, pm) in prob_models.items():
        qs = np.vstack([full_posterior(scores[i], beta=bval, family=fam, prior_mode=pm, w0w1s=grid.w0w1s)
                        for i in range(n)])
        full_posteriors[mname] = qs
        nlls = -np.log(np.clip(qs[np.arange(n), targets], 1e-300, 1.0))
        full_nll[mname] = {
            "mean_nll": float(nlls.mean()),
            "uniform_nll_ref": float(math.log(len(grid.names))),
            "by_level": {lv: float(nlls[np.array([x == lv for x in levels])].mean()) for lv in LEVEL_ORDER},
        }
        ret = {}
        for k in (1, 2, 3, 5, 10, 86):
            rm = np.array([qs[i, top_k_indices(scores[i], k)].sum() for i in range(n)])
            ret[str(k)] = {
                "mean": float(rm.mean()),
                "median": float(np.median(rm)),
                "min": float(rm.min()),
                "q10": float(np.percentile(rm, 10)),
                "q90": float(np.percentile(rm, 90)),
            }
        retained_mass[mname] = ret

        # Multiclass ratio probability calibration
        w_probs = np.zeros((n, 3), dtype=np.float64)
        w_true_idx = np.zeros(n, dtype=np.int64)
        for ri, wv in enumerate(RATIOS):
            mw = np.abs(grid.w0w1s - wv) < 1e-6
            w_probs[:, ri] = qs[:, mw].sum(axis=1)
        for i in range(n):
            wt = round(float(grid.w0w1s[targets[i]]), 1)
            w_true_idx[i] = RATIOS.index(wt)
        w_nll = -np.log(np.clip(w_probs[np.arange(n), w_true_idx], 1e-300, 1.0))
        w_onehot = np.eye(3)[w_true_idx]
        w_brier = np.sum((w_probs - w_onehot) ** 2, axis=1)
        ratio_prob_stats[mname] = {
            "mean_ratio_nll": float(w_nll.mean()),
            "mean_ratio_multiclass_brier": float(w_brier.mean()),
            "argmax_ratio_accuracy": float(np.mean(np.argmax(w_probs, axis=1) == w_true_idx)),
        }

    # Per-variant confidence, Brier score, reliability, and sigma widths/coverage
    uncertainty_by_variant = {}
    prob_variant_map = {
        "window5": "linear_uniform",
        "vote5": "linear_uniform",
        "window2": "linear_uniform",
        "window3": "linear_uniform",
        "window86": "linear_uniform",
        "profile5": "profile_uniform",
        "window5_eqratio": "linear_equal_ratio",
        "baseline": "linear_uniform",
    }
    for vname, mname in prob_variant_map.items():
        qs = full_posteriors[mname]
        rows = pred_rows[vname]
        confs = np.array([
            near_hit_confidence(rows[i]["theta"], rows[i]["eps"], rows[i]["w0w1"], qs[i], grid)
            for i in range(n)
        ])
        hits = nom_near_map[vname].astype(np.float64)
        brier_cases = (confs - hits) ** 2
        fit_ref_v = float(fit_summary["fit_set_metrics"].get(vname, {}).get("nominal_near_pooled", p_ref_w5))
        ref_brier_cases = (p_ref_w5 - hits) ** 2
        own_ref_brier_cases = (fit_ref_v - hits) ** 2
        p_pred_ratio = np.array([
            float(qs[i, np.abs(grid.w0w1s - rows[i]["w0w1"]) < 1e-6].sum())
            for i in range(n)
        ])
        ratio_correct = np.array([
            float(abs(rows[i]["w0w1"] - grid.w0w1s[targets[i]]) < 1e-6)
            for i in range(n)
        ])

        entry = {
            "score_model": mname,
            "mean_confidence": float(confs.mean()),
            "empirical_nominal_near": float(hits.mean()),
            "brier_score": float(brier_cases.mean()),
            "brier_vs_primary_fit_ref": paired_scalar_bootstrap(brier_cases, ref_brier_cases),
            "brier_vs_own_fit_ref": paired_scalar_bootstrap(brier_cases, own_ref_brier_cases),
            "primary_fit_ref_p": p_ref_w5,
            "own_fit_ref_p": fit_ref_v,
            "reliability_5bins": reliability_bins(confs, hits),
            "mean_pred_ratio_prob": float(p_pred_ratio.mean()),
            "empirical_ratio_accuracy": float(ratio_correct.mean()),
            "ratio_pred_brier": float(np.mean((p_pred_ratio - ratio_correct) ** 2)),
        }
        if "theta_sigma" in rows[0]:
            ts = np.array([r["theta_sigma"] for r in rows])
            es = np.array([r["eps_sigma"] for r in rows])
            ws = np.array([r["w0w1_sigma"] for r in rows])
            # Also compare RMS around action vs posterior Std around mean
            std_t = np.array([math.sqrt(max(0.0, float(np.sum(qs[i] * (grid.thetas - np.sum(qs[i] * grid.thetas)) ** 2)))) for i in range(n)])
            std_e = np.array([math.sqrt(max(0.0, float(np.sum(qs[i] * (grid.epss - np.sum(qs[i] * grid.epss)) ** 2)))) for i in range(n)])
            cov_flags = np.array([
                int(abs(rows[i]["theta"] - grid.thetas[targets[i]]) <= 2.0 * ts[i] + 1e-9
                    and abs(rows[i]["eps"] - grid.epss[targets[i]]) <= 2.0 * es[i] + 1e-9)
                for i in range(n)
            ])
            entry["sigmas"] = {
                "theta_rms_mean": float(ts.mean()),
                "theta_rms_median": float(np.median(ts)),
                "theta_2sigma_fullwidth_mean": float((4.0 * ts).mean()),
                "theta_std_around_mean_avg": float(std_t.mean()),
                "eps_rms_mean": float(es.mean()),
                "eps_rms_median": float(np.median(es)),
                "eps_2sigma_fullwidth_mean": float((4.0 * es).mean()),
                "eps_std_around_mean_avg": float(std_e.mean()),
                "w0w1_rms_mean": float(ws.mean()),
                "joint_2sigma_coverage_pooled": float(cov_flags.mean()),
                "joint_2sigma_coverage_by_level": {
                    lv: float(cov_flags[np.array([x == lv for x in levels])].mean())
                    for lv in LEVEL_ORDER
                },
            }
        uncertainty_by_variant[vname] = entry

    oracle = compute_oracle_diagnostics(scores, targets, levels, profiles, grid)
    ambiguity = compute_ambiguity_and_false_consensus(
        scores, targets, levels, profiles, beta_lin, grid, pred_rows["window5"], nom_near_map["window5"]
    )

    elapsed = time.monotonic() - t_start
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = {
        "mode": "reserved_diagnostics",
        "started_utc": started,
        "revision": git_rev(),
        "dataset": REV,
        "protocol": VERSION,
        "lock_sha256": sha(Path("uv.lock")),
        "data_root": str(root),
        "split": "train",
        "index_range": [480, 719],
        "n_cases": n,
        "distinct_targets": int(len(triple_counts)),
        "triple_multiplicity_summary": {
            "min": int(min(triple_counts.values())),
            "median": float(np.median(list(triple_counts.values()))),
            "max": int(max(triple_counts.values())),
            "n_seen_once": int(sum(1 for c in triple_counts.values() if c == 1)),
            "n_seen_ge_2": int(sum(1 for c in triple_counts.values() if c >= 2)),
        },
        "level_counts": {lv: levels.count(lv) for lv in LEVEL_ORDER},
        "profile_counts": {pr: profiles.count(pr) for pr in PROFILE_ORDER},
        "parity_mismatches": res["parity_mismatches"],
        "fitted_parameters": {
            "beta_lin": beta_lin,
            "beta_prof": beta_prof,
            "beta_eq": beta_eq,
            "window5_fit_constant_ref": p_ref_w5,
            "fit_summary_sha256": sha(args.fit_summary),
        },
        "gen_seconds": res["gen_seconds"],
        "score_seconds": res["score_seconds"],
        "total_seconds": elapsed,
        "max_rss_mb": rss_mb,
        "artifacts": {"diag_480_719_scores.npz": npz_sha},
        "oracle": oracle,
        "variant_metrics": var_metrics,
        "ratio_confusion": ratio_cm,
        "subgroups": subgroups,
        "shift_decomposition": shifts,
        "paired_contrasts": paired_contrasts,
        "primary_triple_cluster_bootstrap": primary_triple_cluster,
        "full_nll": full_nll,
        "retained_mass": retained_mass,
        "ratio_prob_stats": ratio_prob_stats,
        "uncertainty_by_variant": uncertainty_by_variant,
        "ambiguity_and_false_consensus": ambiguity,
        "status": "complete",
    }
    out_path = args.out_dir / "diag_480_719_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    out_sha = sha(out_path)
    print(f"Wrote {out_path} (sha256={out_sha})")
    print(f"Wrote {npz_path} (sha256={npz_sha})")
    print(f"Total seconds: {elapsed:.2f}s, max RSS: {rss_mb:.1f} MB")
    print(f"Distinct generating triples: {len(triple_counts)} / 86")
    print("\n--- Reserved Diagnostics (480..719) Variant Summary ---")
    print(f"{'variant':16s} {'overall':>8s} {'easy':>7s} {'med':>7s} {'hard':>7s} {'exact':>6s} {'near':>6s} {'offg':>6s}")
    for vn in variants:
        m = var_metrics[vn]
        print(f"{vn:16s} {m['overall']:8.4f} {m['easy']['near']:7.3f} {m['medium']['near']:7.3f} "
              f"{m['hard']['near']:7.3f} {m['pooled_exact_count']:6d} {m['pooled_near_count']:6d} {m['off_grid_count']:6d}")
    print("\n--- Key Paired Contrasts (pp, 95% stratified bootstrap CI) ---")
    for cname in ("window5_vs_baseline", "uniform5_vs_baseline", "proportional5_vs_baseline",
                  "vote5_vs_baseline", "window5_vs_vote5", "vote5_vs_uniform5",
                  "window5_vs_uwindow5", "window5_vs_window5_eqratio", "profile5_vs_window5"):
        pc = paired_contrasts[cname]
        print(f"{cname:28s}: {pc['diff_pp']:+6.2f} pp [{pc['ci_2p5_pp']:+6.2f}, {pc['ci_97p5_pp']:+6.2f}]")
    w5u = uncertainty_by_variant["window5"]
    print(f"\n--- H3 (window5) Brier ---")
    print(f"Brier(window5 conf) = {w5u['brier_score']:.4f} vs Brier(const fit ref {p_ref_w5:.4f}) = {w5u['brier_vs_primary_fit_ref']['mean_y']:.4f} "
          f"(diff = {w5u['brier_vs_primary_fit_ref']['diff']:+.4f} [{w5u['brier_vs_primary_fit_ref']['ci_2p5']:+.4f}, {w5u['brier_vs_primary_fit_ref']['ci_97p5']:+.4f}])")


if __name__ == "__main__":
    main()

"""Evaluation wrappers around the official scorer plus reliability analyses."""
import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from . import core  # noqa: F401  (ensures starter path)
from atoms_challenge.metrics import pooled, selective_curve  # noqa: E402
from atoms_challenge.run import evaluate as official_evaluate  # noqa: E402

OFFICIAL_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
FINE_FRACTIONS = tuple(round(f, 2) for f in np.arange(0.05, 1.0001, 0.05))
MIN_F1 = 0.8  # official starter failure threshold (F1 < 0.8)
SCORES = ["official_gaussian", "official_raw", "agreement", "combined"]


def _num(v):
    if v in ("", None):
        return None
    try:
        return float(v)
    except ValueError:
        return v


def read_per_image(path):
    with Path(path).open(newline="") as fh:
        rows = [{k: _num(v) if k not in ("image_id", "group_id", "noise_level", "domain", "method") else v
                 for k, v in r.items()} for r in csv.DictReader(fh)]
    for r in rows:
        for k in ("tp", "fp", "fn"):
            r[k] = int(r[k])
    return rows


def run_official(dataset, split, pred_csv, out):
    """Score a predictions CSV with the unmodified official evaluator."""
    summary = official_evaluate(str(dataset), str(pred_csv), str(out), split=split, tolerance=2.0)
    return summary, read_per_image(Path(out) / "per_image.csv")


def curve_with_scores(rows, scores, fractions=OFFICIAL_FRACTIONS):
    """Official selective_curve after substituting image_confidence."""
    rr = [{**r, "image_confidence": float(scores[r["image_id"]])} for r in rows]
    return selective_curve(rr, fractions=fractions, minimum_f1=MIN_F1)


def tie_stats(scores):
    vals = np.array(list(scores.values()), float)
    uniq, counts = np.unique(vals, return_counts=True)
    tied = counts[counts > 1]
    return {"n_images": int(len(vals)), "n_distinct_scores": int(len(uniq)),
            "n_images_in_ties": int(tied.sum()), "n_tied_values": int(len(tied)),
            "largest_tie": int(tied.max()) if len(tied) else 1,
            "n_zero_scores": int((vals == 0).sum())}


def _average_curves(curves):
    keys = ["accepted_failure_rate", "reliable_yield", "f1", "mean_error_px"]
    out = []
    for i, base in enumerate(curves[0]):
        row = {k: base[k] for k in ("requested_coverage", "coverage", "accepted_images", "total_images")}
        for k in keys:
            vals = [c[i][k] for c in curves if c[i][k] is not None]
            row[k] = float(np.mean(vals)) if vals else None
            row[k + "_p2.5"] = float(np.percentile(vals, 2.5)) if vals else None
            row[k + "_p97.5"] = float(np.percentile(vals, 97.5)) if vals else None
        out.append(row)
    return out


def random_tiebreak_curve(rows, scores, n=1000, seed=20261216, fractions=OFFICIAL_FRACTIONS):
    """Supplementary: same score ordering, ties broken uniformly at random (n seeds)."""
    ids = [r["image_id"] for r in rows]
    s = np.array([scores[i] for i in ids], float)
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(n):
        order = np.lexsort((rng.random(len(ids)), -s))  # primary -score, random secondary
        rank_score = {ids[k]: float(len(ids) - pos) for pos, k in enumerate(order)}
        curves.append(curve_with_scores(rows, rank_score, fractions))
    return _average_curves(curves)


def random_ranking_curve(rows, n=1000, seed=20261217, fractions=OFFICIAL_FRACTIONS):
    """Random-ranking baseline: mean (and 2.5/97.5 pct) over n seeded permutations."""
    ids = [r["image_id"] for r in rows]
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(n):
        perm = rng.permutation(len(ids))
        curves.append(curve_with_scores(rows, {ids[k]: float(len(ids) - p) for p, k in enumerate(perm)}, fractions))
    out = _average_curves(curves)
    base_rate = sum(r["f1"] < MIN_F1 for r in rows) / len(rows)
    for row in out:
        row["theoretical_expected_failure_rate"] = base_rate
    return out


def _spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return math.nan
    return float(spearmanr(x, y).statistic)


def spearman_grouped(rows, scores, outcome, n_boot=2000, seed=20261218):
    """Spearman(score, outcome) with a group bootstrap that resamples whole base scenes.

    Images whose outcome is undefined (e.g. no matched columns -> no error) are
    excluded from that correlation and counted.
    """
    use = [r for r in rows if r[outcome] is not None]
    x = np.array([scores[r["image_id"]] for r in use], float)
    y = np.array([r[outcome] for r in use], float)
    g = np.array([r["group_id"] for r in use])
    rho = _spearman(x, y)
    groups = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in groups}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        take = np.concatenate([idx[k] for k in rng.choice(groups, len(groups), replace=True)])
        boot.append(_spearman(x[take], y[take]))
    boot = np.array(boot)
    boot = boot[np.isfinite(boot)]
    return {"rho": rho, "ci_low": float(np.percentile(boot, 2.5)) if len(boot) else math.nan,
            "ci_high": float(np.percentile(boot, 97.5)) if len(boot) else math.nan,
            "n_images": len(use), "n_excluded_undefined": len(rows) - len(use),
            "n_groups": int(len(groups)), "n_boot_valid": int(len(boot))}


def pooled_grouped_ci(rows, n_boot=2000, seed=20261219):
    """Grouped (base-scene) bootstrap CI of pooled F1 and mean matched error."""
    groups = sorted({r["group_id"] for r in rows})
    by = {k: [r for r in rows if r["group_id"] == k] for k in groups}
    rng = np.random.default_rng(seed)
    f1s, errs = [], []
    for _ in range(n_boot):
        sample = [r for k in rng.choice(groups, len(groups), replace=True) for r in by[k]]
        p = pooled(sample)
        f1s.append(p["f1"])
        if p["mean_error_px"] is not None:
            errs.append(p["mean_error_px"])
    return {"f1_ci": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
            "mean_error_ci": [float(np.percentile(errs, 2.5)), float(np.percentile(errs, 97.5))],
            "n_groups": len(groups), "n_boot": n_boot}


def median_error_pooled(dataset_errors):
    return float(np.median(dataset_errors)) if len(dataset_errors) else None

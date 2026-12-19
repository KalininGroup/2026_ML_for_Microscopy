"""Retrospective, budget-matched targeting benchmark on paired AFM registrations.

The candidate ranker sees only survey scores and a BSD relief proxy. The reveal
uses already acquired EDS and AFM, not independent measurements. Coverage masks
define a fixed common evaluable support, not a deployable survey-only FOV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import convolve
from scipy.stats import rankdata

METHODS = ("combined", "chemistry_only", "relief_only")


def disk_offsets(radius):
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return np.column_stack((y[y*y+x*x <= radius*radius], x[y*y+x*x <= radius*radius]))


def select(score, eligible, budget, min_separation):
    """Stable greedy selection; return (y, x) coordinates, never overlapping ROIs."""
    ids = np.flatnonzero(eligible & np.isfinite(score))
    order = ids[np.argsort(-score.ravel()[ids], kind="stable")]
    points = []
    for flat in order:
        y, x = np.unravel_index(flat, score.shape)
        if all((y-u)**2+(x-v)**2 >= min_separation**2 for u, v in points):
            points.append((int(y), int(x)))
            if len(points) == budget:
                break
    return points


def _validate(ml, saved, offset):
    shape = np.asarray(ml["survey_oof_score"]).shape
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("Expected 2D EDS-grid maps")
    for k in ("survey_oof_score", "survey_coverage", "survey_fold", "bsd_height_std",
              "valid_mask", "low_yield_mask", "labels", "survey_outside_train_range"):
        if np.asarray(ml[k]).shape != shape:
            raise ValueError(f"Bad ML grid shape: {k}")
    for v in (saved, offset):
        for k in ("height", "valid", "coverage"):
            if np.asarray(v[k]).shape != shape:
                raise ValueError(f"Bad AFM grid shape: {k}")
        for k in ("x_pixel", "y_pixel", "x_stage_sem_frame", "y_stage_sem_frame"):
            if not np.array_equal(v[k], ml[k]):
                raise ValueError(f"Different AFM/EDS grids: {k}")
    if not np.isin(ml["labels"], [-1, 0, 1, 2]).all():
        raise ValueError("Unexpected brass labels")
    p = ml["survey_oof_score"]
    finite = np.isfinite(p)
    if np.any((p[finite] < 0) | (p[finite] > 1)):
        raise ValueError("Invalid chemistry score")
    if np.any(ml["bsd_height_std"][np.isfinite(ml["bsd_height_std"])] < 0):
        raise ValueError("Negative BSD standard deviation")
    return shape


def benchmark(ml, saved, offset, *, budget=5, radius=3, min_separation=8,
              min_coverage=.8, min_assigned=.8, cu_fraction=.5,
              relief_threshold_nm=31.45, random_repeats=1000, seed=42):
    """Return summary, selected-ROI table, budget curve, masks and scores.

    The joint endpoint is Cu-higher signal in the EDS ROI and a robust AFM
    p95-p5 height range above a fixed threshold, separately for both placements.
    An unresolved EDS ROI cannot count as a hit. It is reported separately.
    """
    shape = _validate(ml, saved, offset)
    if budget < 1 or radius < 1 or min_separation <= 2*radius or random_repeats < 1:
        raise ValueError("Positive budget/radius/repeats and nonoverlapping separation required")
    if not (0 < min_coverage <= 1 and 0 < min_assigned <= 1 and 0 <= cu_fraction <= 1):
        raise ValueError("Fractions outside valid range")
    if not np.isfinite(relief_threshold_nm) or relief_threshold_nm <= 0:
        raise ValueError("Relief threshold must be positive and finite")
    p = np.asarray(ml["survey_oof_score"], float)
    relief = np.asarray(ml["bsd_height_std"], float)
    common = (ml["survey_coverage"].astype(bool) & np.isfinite(p) &
              (ml["survey_fold"] >= 0) & np.isfinite(relief) &
              ml["valid_mask"].astype(bool) &
              saved["valid"].astype(bool) & offset["valid"].astype(bool) &
              np.isfinite(saved["height"]) & np.isfinite(offset["height"]))
    offsets = disk_offsets(radius)
    kernel = np.zeros((2*radius+1, 2*radius+1), int)
    kernel[offsets[:, 0]+radius, offsets[:, 1]+radius] = 1
    n_disk = len(offsets)
    coverage = convolve(common.astype(int), kernel, mode="constant", cval=0) / n_disk
    eligible = common & (coverage >= min_coverage)
    if not eligible.any():
        raise ValueError("No common evaluable ROI centers")
    rank = np.full(shape, np.nan)
    rank[eligible] = rankdata(relief[eligible], method="average") / eligible.sum()
    scores = {"combined": p*rank, "chemistry_only": p, "relief_only": rank}
    chosen = {name: select(scores[name], eligible, budget, min_separation) for name in METHODS}
    if any(len(v) != budget for v in chosen.values()):
        raise ValueError("Cannot fill budget for every policy; reduce budget or separation")

    # Outcome revelation only after scores and deterministic choices are fixed.
    # All policies and both AFM variants use the SAME common cells within a disk.
    labels = ml["labels"]
    known = np.isin(labels, [0, 1]) & ~ml["low_yield_mask"].astype(bool)
    outcomes = {}
    for y, x in np.argwhere(eligible):
        yy, xx = offsets[:, 0]+y, offsets[:, 1]+x
        inside = (yy >= 0) & (xx >= 0) & (yy < shape[0]) & (xx < shape[1])
        yy, xx = yy[inside], xx[inside]
        keep = common[yy, xx]
        yy, xx = yy[keep], xx[keep]
        k = known[yy, xx]
        n_known = int(k.sum())
        frac = float((labels[yy[k], xx[k]] == 1).mean()) if n_known else np.nan
        resolved = bool(n_known / len(yy) >= min_assigned)
        cu_hit = bool(resolved and frac >= cu_fraction)
        ranges = {}
        for name, grid in (("saved", saved), ("offset", offset)):
            q = np.percentile(grid["height"][yy, xx]*1000., [5, 95])
            ranges[name] = float(q[1]-q[0])
        h0 = ranges["saved"] >= relief_threshold_nm
        h1 = ranges["offset"] >= relief_threshold_nm
        outcomes[(int(y), int(x))] = dict(
            x_eds_pixel=int(x), y_eds_pixel=int(y), common_pixels=len(yy),
            common_coverage=float(coverage[y, x]), assigned_fraction=n_known/len(yy),
            cu_higher_fraction_assigned=frac, chemistry_resolved=resolved,
            cu_hit=cu_hit, relief_saved_nm=ranges["saved"], relief_offset_nm=ranges["offset"],
            relief_hit_saved=bool(h0), relief_hit_offset=bool(h1),
            joint_saved=bool(cu_hit and h0), joint_offset=bool(cu_hit and h1),
            joint_both=bool(cu_hit and h0 and h1), oof_cu_score=float(p[y, x]),
            bsd_relief_percentile=float(rank[y, x]),
            outside_training_feature_range=bool(ml["survey_outside_train_range"][y,x]))

    # Baseline uses identical support, budget, radius and separation.
    rng = np.random.default_rng(seed)
    ids = np.flatnonzero(eligible)
    random = []
    for _ in range(random_repeats):
        score = np.full(shape, np.nan)
        score.ravel()[ids] = rng.random(len(ids))
        points = select(score, eligible, budget, min_separation)
        if len(points) == budget:
            random.append(points)
    if not random:
        raise ValueError("Random baseline could not fill the budget")
    metrics = ("cu_hit", "relief_hit_saved", "relief_hit_offset",
               "joint_saved", "joint_offset", "joint_both")
    rows = []
    curves = []
    summaries = []
    for name in METHODS:
        points = chosen[name]
        for j, pt in enumerate(points, 1):
            rows.append(dict(policy=name, priority=j, **outcomes[pt], score=float(scores[name][pt])))
        for metric in metrics:
            vals = [int(outcomes[pt][metric]) for pt in points]
            summaries.append(dict(policy=name, endpoint=metric, hits=sum(vals), mean_hits=float(sum(vals)),
                                  q05_hits=np.nan, q95_hits=np.nan, budget=budget,
                                  unresolved_chemistry=sum(not outcomes[pt]["chemistry_resolved"] for pt in points),
                                  random_fraction_at_least_as_many_hits=np.nan))
            for j, h in enumerate(np.cumsum(vals), 1):
                curves.append(dict(policy=name, endpoint=metric, budget=j, mean_hits=int(h),
                                   q05_hits=np.nan, q95_hits=np.nan))
    for metric in metrics:
        r = np.cumsum([[int(outcomes[pt][metric]) for pt in points] for points in random], axis=1)
        low, high = np.percentile(r, [5,95], axis=0)
        summaries.append(dict(policy="random", endpoint=metric, hits=np.nan, mean_hits=float(r[:, -1].mean()),
                              q05_hits=float(low[-1]), q95_hits=float(high[-1]), budget=budget,
                              unresolved_chemistry=float(np.mean([sum(not outcomes[pt]["chemistry_resolved"] for pt in points) for points in random])),
                              random_fraction_at_least_as_many_hits=np.nan))
        for row in summaries:
            if row["endpoint"] == metric and row["policy"] != "random":
                row["random_fraction_at_least_as_many_hits"] = float(np.mean(r[:, -1] >= row["hits"]))
        for j in range(budget):
            curves.append(dict(policy="random", endpoint=metric, budget=j+1, mean_hits=float(r[:,j].mean()),
                               q05_hits=float(low[j]), q95_hits=float(high[j])))
    return dict(summary=pd.DataFrame(summaries), rois=pd.DataFrame(rows), curve=pd.DataFrame(curves),
                common=common, eligible=eligible, scores=scores, outcomes=outcomes,
                random_completed=len(random), random_requested=random_repeats)

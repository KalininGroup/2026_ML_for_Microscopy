"""Descriptive comparison helpers.

Everything here is exploratory. With two experimental days there is no
replication at the level of the day, so no p-value against a day effect would
be interpretable; effect sizes and dispersion comparisons are reported instead.
The unit of analysis is stated explicitly by every function: trajectories are
never treated as independent biological replicates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILES = [0.05, 0.25, 0.50, 0.75, 0.95]


def describe(x) -> dict:
    x = np.asarray(pd.to_numeric(pd.Series(x), errors="coerce"), float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0, **{f"q{int(q*100):02d}": np.nan for q in QUANTILES},
                "mean": np.nan, "sd": np.nan, "iqr": np.nan}
    q = np.quantile(x, QUANTILES)
    return {"n": int(x.size), **{f"q{int(qq*100):02d}": float(v)
                                 for qq, v in zip(QUANTILES, q)},
            "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if x.size > 1 else np.nan,
            "iqr": float(q[3] - q[1])}


def cliffs_delta(a, b) -> float:
    """Rank-based effect size in [-1, 1]; 0 means complete overlap.

    Computed from the Mann-Whitney U statistic, so it is exact and does not
    build an n_a x n_b matrix.
    """
    a = np.asarray(pd.to_numeric(pd.Series(a), errors="coerce"), float)
    b = np.asarray(pd.to_numeric(pd.Series(b), errors="coerce"), float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return np.nan
    allv = np.concatenate([a, b])
    r = pd.Series(allv).rank().to_numpy()
    ra = r[:a.size].sum()
    U = ra - a.size * (a.size + 1) / 2.0
    return float(2.0 * U / (a.size * b.size) - 1.0)


def compare(a, b, label_a="D1", label_b="D2") -> dict:
    """Two-group descriptive comparison with absolute and relative effects."""
    da, db = describe(a), describe(b)
    out = {f"{label_a}_{k}": v for k, v in da.items()}
    out.update({f"{label_b}_{k}": v for k, v in db.items()})
    out["abs_diff_median"] = db["q50"] - da["q50"]
    denom = abs(da["q50"])
    out["rel_diff_median"] = (db["q50"] - da["q50"]) / denom if denom > 0 else np.nan
    out["ratio_median"] = db["q50"] / da["q50"] if da["q50"] not in (0, np.nan) else np.nan
    out["cliffs_delta"] = cliffs_delta(a, b)
    return out


def js_distance(p, q, base: float = 2.0) -> float:
    """Jensen-Shannon distance (square root of the divergence) in [0, 1]."""
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    p = np.where(np.isfinite(p) & (p > 0), p, 0.0)
    q = np.where(np.isfinite(q) & (q > 0), q, 0.0)
    if p.sum() <= 0 or q.sum() <= 0:
        return np.nan
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def _kl(u, v):
        mask = u > 0
        return float(np.sum(u[mask] * (np.log(u[mask] / v[mask]) / np.log(base))))

    jsd = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
    return float(np.sqrt(max(jsd, 0.0)))


def prevalence_vector(labels: pd.Series, categories) -> np.ndarray:
    c = labels.astype(str).value_counts()
    v = np.array([c.get(str(k), 0) for k in categories], float)
    return v / v.sum() if v.sum() > 0 else v


def group_prevalence(df: pd.DataFrame, by: str, col: str,
                     categories=None) -> pd.DataFrame:
    """Prevalence of `col` within each level of `by` (rows sum to 1)."""
    if categories is None:
        categories = sorted(df[col].astype(str).unique())
    rows = {}
    for g, sub in df.groupby(by):
        rows[g] = prevalence_vector(sub[col], categories)
    return pd.DataFrame(rows, index=[str(c) for c in categories]).T


def within_between(values: pd.Series, movie: pd.Series, well: pd.Series,
                   day: pd.Series) -> dict:
    """Spread of a movie-level statistic within vs between days.

    `values` must already be one number per movie. Within-day spread is the
    pooled standard deviation of movies inside each well (the only replication
    actually available), between-day spread is the difference of the
    well-equal-weighted day means.
    """
    df = pd.DataFrame({"v": pd.to_numeric(values, errors="coerce"),
                       "movie": movie, "well": well, "day": day}).dropna(subset=["v"])
    if df.empty:
        return {}
    per_well = df.groupby(["day", "well"]).v.agg(["mean", "std", "count"])
    within_sd = float(np.sqrt(np.nansum((per_well["std"] ** 2) * (per_well["count"] - 1))
                              / max(np.nansum(per_well["count"] - 1), 1)))
    day_mean = per_well.groupby("day")["mean"].mean()   # equal weight per well
    between = float(day_mean.max() - day_mean.min()) if len(day_mean) > 1 else np.nan
    return {"within_well_pooled_sd": within_sd,
            "between_day_difference": between,
            "between_over_within": between / within_sd if within_sd > 0 else np.nan,
            **{f"day_mean_{d}": float(v) for d, v in day_mean.items()},
            "n_movies": int(len(df))}


def movie_level_js(df: pd.DataFrame, cat_col: str, categories=None) -> pd.DataFrame:
    """Pairwise JS distance between the categorical profiles of every movie."""
    Pm = group_prevalence(df, "movie_id", cat_col, categories)
    ids = list(Pm.index)
    rows = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            rows.append({"movie_a": ids[i], "movie_b": ids[j],
                         "js": js_distance(Pm.loc[ids[i]].to_numpy(),
                                           Pm.loc[ids[j]].to_numpy())})
    return pd.DataFrame(rows)


def label_pair(a_day, b_day, a_well, b_well) -> str:
    if a_well == b_well:
        return "within_well"
    if a_day == b_day:
        return "within_day_between_well"
    return "between_day"

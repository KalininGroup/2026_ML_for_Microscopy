"""Task 2 - multi-condition differentiation metrics.

Every metric is computed from the equal-well fingerprint by default, because
wells are the closest thing to an independent biological replicate that this
design provides.  Trajectory counts are reported, but are never used as a
replication count.

Undefined quantities are propagated as NaN together with an explicit flag.
They are never silently replaced by zero: "we could not measure it" and "we
measured it to be zero" are different statements.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (HALDANE, NOISE, NOISE_LABELS, POPULATIONS, RARE_MAX_PREVALENCE,
                     SUPPORT, UNIVERSAL_MAX_RELATIVE_RANGE,
                     UNIVERSAL_MIN_PER_CONDITION)

KEY = ["family", "model_id", "analysis", "population", "cluster"]


def _entropy_specificity(P: np.ndarray) -> np.ndarray:
    """1 - normalised entropy of the condition-normalised prevalence vector.

    0 means the phenotype is equally prevalent in every condition, 1 means it
    occurs in exactly one.  An all-zero or single-condition vector has no
    defined specificity and returns NaN.
    """
    n_cond = np.sum(np.isfinite(P), axis=1)
    tot = np.nansum(P, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        Q = P / tot[:, None]
        L = np.where(Q > 0, Q * np.log(Q), 0.0)
        H = -np.nansum(L, axis=1) / np.log(np.maximum(n_cond, 2))
    out = 1.0 - H
    out[(tot <= 0) | (n_cond < 2)] = np.nan
    return out


def _pooled_within_sd(sd: np.ndarray, nw: np.ndarray) -> np.ndarray:
    """Pooled within-condition between-well SD; NaN when no condition has 2+ wells."""
    w = np.where(np.isfinite(sd) & (nw >= 2), nw - 1.0, np.nan)
    num = np.nansum(w * np.square(np.where(np.isfinite(sd), sd, 0.0)), axis=1)
    den = np.nansum(w, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.sqrt(num / den)
    out[den <= 0] = np.nan
    return out


def _preferred_subset(P: np.ndarray, groups: list) -> tuple:
    """Largest-gap split of the sorted condition vector.

    Returns (preferred condition names joined by '+', size, gap in pp).  A
    phenotype is NOT forced onto one condition: the preferred set may contain
    several conditions, or may be empty when no gap is convincing.
    """
    n, g = P.shape
    names, sizes, gaps = [], np.zeros(n), np.full(n, np.nan)
    order = np.argsort(-np.where(np.isfinite(P), P, -np.inf), axis=1)
    S = np.take_along_axis(P, order, axis=1)
    rng = np.nanmax(P, axis=1) - np.nanmin(P, axis=1)
    for i in range(n):
        row, idx = S[i], order[i]
        ok = np.isfinite(row)
        row, idx = row[ok], idx[ok]
        if row.size < 2 or not np.isfinite(rng[i]) or rng[i] <= 0:
            names.append("")
            continue
        d = row[:-1] - row[1:]
        j = int(np.argmax(d))
        gap = float(d[j])
        # the gap must be both absolutely and relatively convincing, and must
        # not simply separate the whole vector from nothing
        if gap >= 0.02 and gap >= 0.5 * rng[i] and (j + 1) < row.size:
            sel = [groups[k] for k in idx[:j + 1]]
            names.append("+".join(sorted(sel)))
            sizes[i] = j + 1
            gaps[i] = gap
        else:
            names.append("")
    return names, sizes, gaps


def multi_condition_metrics(fp: pd.DataFrame, value: str = "p_equal_well"
                            ) -> pd.DataFrame:
    """Collapse the long fingerprint table into one row per cluster."""
    if fp.empty:
        return pd.DataFrame()
    fp = fp.copy()
    fp["cluster"] = fp.cluster.astype(str)

    def wide(col):
        return fp.pivot_table(index=KEY, columns="group", values=col,
                              aggfunc="first")

    P = wide(value)
    groups = list(P.columns)
    # The pivot spans every group seen in ANY population, so a population that
    # does not contain a group has NaN there.  That absence must stay NaN: a
    # condition that was not observed in this population is not a condition in
    # which the phenotype was measured to be absent.  Every other per-group
    # matrix is masked to the same pattern before any min/sum is taken.
    present = P.notna()

    def grid(col, default=np.nan):
        g = wide(col).reindex(columns=groups)
        return g.where(present, other=default)

    SD = grid("p_well_sd")
    NW = grid("n_wells")
    NM = grid("n_movies")
    NMP = grid("n_movies_present")
    NWP = grid("n_wells_present")
    N = grid("n")
    DEN = grid("denominator_labelled")
    DENP = grid("denominator_parent")

    Pv, Nv, Dv = P.to_numpy(float), N.to_numpy(float), DEN.to_numpy(float)
    out = pd.DataFrame(index=P.index)
    out["n_conditions_evaluated"] = np.isfinite(Pv).sum(axis=1)

    # ---- 1-3 spread and specificity
    out["prevalence_max"] = np.nanmax(Pv, axis=1)
    out["prevalence_min"] = np.nanmin(Pv, axis=1)
    out["prevalence_range"] = out.prevalence_max - out.prevalence_min
    out["prevalence_range_pp"] = out.prevalence_range * 100
    out["prevalence_sd_across_conditions"] = np.nanstd(Pv, axis=1, ddof=1)
    out["prevalence_mean_across_conditions"] = np.nanmean(Pv, axis=1)
    out["biological_specificity_entropy"] = _entropy_specificity(Pv)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["relative_range"] = np.where(
            out.prevalence_mean_across_conditions > 0,
            out.prevalence_range / out.prevalence_mean_across_conditions,
            np.nan)

    top = np.full(len(out), "", dtype=object)
    bot = np.full(len(out), "", dtype=object)
    ok = np.isfinite(Pv).any(axis=1)
    ai = np.nanargmax(np.where(np.isfinite(Pv), Pv, -np.inf), axis=1)
    bi = np.nanargmin(np.where(np.isfinite(Pv), Pv, np.inf), axis=1)
    top[ok] = [groups[i] for i in ai[ok]]
    bot[ok] = [groups[i] for i in bi[ok]]
    out["top_condition"] = top
    out["bottom_condition"] = bot

    # ---- 4-5 one-versus-rest for the top condition (per-condition values are
    # written separately by `one_vs_rest_table`)
    rowsum = np.nansum(Pv, axis=1)
    cnt = np.isfinite(Pv).sum(axis=1)
    pt = Pv[np.arange(len(Pv)), ai]
    with np.errstate(invalid="ignore", divide="ignore"):
        rest = (rowsum - np.where(np.isfinite(pt), pt, 0.0)) / np.maximum(cnt - 1, 1)
    out["top_vs_rest_absolute_pp"] = (pt - rest) * 100
    nt = Nv[np.arange(len(Nv)), ai]
    dt = Dv[np.arange(len(Dv)), ai]
    nr = np.nansum(Nv, axis=1) - nt
    dr = np.nansum(Dv, axis=1) - dt
    with np.errstate(invalid="ignore", divide="ignore"):
        out["top_vs_rest_log2_ratio_haldane"] = np.log2(
            ((nt + HALDANE) / (dt + 2 * HALDANE))
            / ((nr + HALDANE) / (dr + 2 * HALDANE)))
    out["top_condition_n"] = nt
    out["top_condition_denominator"] = dt
    out["rest_n"] = nr
    out["rest_denominator"] = dr
    out["zero_in_some_condition"] = (Nv == 0).any(axis=1)
    out["n_conditions_with_zero"] = (Nv == 0).sum(axis=1)

    # ---- 6 differentiation relative to within-condition well variability
    sd = _pooled_within_sd(SD.to_numpy(float), NW.to_numpy(float))
    out["pooled_within_condition_well_sd"] = sd
    with np.errstate(invalid="ignore", divide="ignore"):
        out["range_over_within_well_sd"] = out.prevalence_range / sd
    out["within_well_sd_undefined"] = ~np.isfinite(sd)

    # ---- 9 observational support
    out["n_wells_total"] = NW.sum(axis=1)
    out["n_wells_present_total"] = NWP.sum(axis=1)
    out["n_movies_total"] = NM.sum(axis=1)
    out["n_movies_present_total"] = NMP.sum(axis=1)
    out["n_trajectories"] = np.nansum(Nv, axis=1)
    out["denominator_total"] = np.nansum(Dv, axis=1)
    out["denominator_parent_total"] = np.nansum(DENP.to_numpy(float), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["prevalence_population"] = np.where(
            out.denominator_total > 0, out.n_trajectories / out.denominator_total,
            np.nan)
        out["prevalence_population_unconditional"] = np.where(
            out.denominator_parent_total > 0,
            out.n_trajectories / out.denominator_parent_total, np.nan)
    out["min_condition_movies"] = NM.min(axis=1)
    out["min_condition_wells"] = NW.min(axis=1)
    out["min_condition_denominator"] = DEN.min(axis=1)

    # ---- preferential subset (a phenotype may prefer SEVERAL conditions)
    names, sizes, gaps = _preferred_subset(Pv, groups)
    out["preferred_conditions"] = names
    out["n_preferred_conditions"] = sizes
    out["preference_gap_pp"] = gaps * 100

    # ---- universal / rare labels
    minp = np.nanmin(Pv, axis=1)
    out["universal_phenotype"] = (
        (minp >= UNIVERSAL_MIN_PER_CONDITION)
        & (out.relative_range <= UNIVERSAL_MAX_RELATIVE_RANGE).to_numpy())
    out["rare_phenotype"] = out.prevalence_population <= RARE_MAX_PREVALENCE
    out["is_noise_category"] = (
        out.index.get_level_values("cluster").astype(str).isin(NOISE_LABELS))

    out = out.reset_index()
    out["population_matched"] = out.population.map(
        lambda p: POPULATIONS[p]["matched"])
    out["population_note"] = out.population.map(lambda p: POPULATIONS[p]["note"])
    return out


def one_vs_rest_table(fp: pd.DataFrame, value: str = "p_equal_well"
                      ) -> pd.DataFrame:
    """Per-condition one-versus-rest enrichment, long format."""
    if fp.empty:
        return pd.DataFrame()
    f = fp.copy()
    f["cluster"] = f.cluster.astype(str)
    g = f.groupby(KEY, observed=True)
    tot_p = g[value].transform("sum")
    cnt = g[value].transform("count")
    tot_n = g["n"].transform("sum")
    tot_d = g["denominator_labelled"].transform("sum")
    with np.errstate(invalid="ignore", divide="ignore"):
        rest_p = (tot_p - f[value]) / np.maximum(cnt - 1, 1)
        f["absolute_enrichment_pp"] = (f[value] - rest_p) * 100
        nr = tot_n - f.n
        dr = tot_d - f.denominator_labelled
        f["relative_enrichment_log2_haldane"] = np.log2(
            ((f.n + HALDANE) / (f.denominator_labelled + 2 * HALDANE))
            / ((nr + HALDANE) / (dr + 2 * HALDANE)))
        f["rest_n"] = nr
        f["rest_denominator"] = dr
    f["observed_zero"] = f.n == 0
    f["depleted_condition_well_sampled"] = (
        f.denominator_labelled >= SUPPORT["min_denominator_in_depleted"])
    cols = KEY + ["group", value, "p_equal_movie", "p_trajectory",
                  "p_equal_well_unconditional", "n", "denominator_labelled",
                  "denominator_parent", "n_wells", "n_wells_present",
                  "n_movies", "n_movies_present", "p_well_sd", "p_well_min",
                  "p_well_max", "absolute_enrichment_pp",
                  "relative_enrichment_log2_haldane", "rest_n",
                  "rest_denominator", "observed_zero",
                  "depleted_condition_well_sampled"]
    return f.reindex(columns=[c for c in cols if c in f.columns])


# ------------------------------------------------------- consistency and LOO
def consistency_and_loo(well: pd.DataFrame, movie: pd.DataFrame,
                        met: pd.DataFrame) -> pd.DataFrame:
    """Well/movie consistency (7) and leave-one-movie-out sensitivity (8).

    Consistency is measured against the cluster's top condition: the fraction
    of (well in the top condition, well in any other condition) pairs in which
    the top condition really is higher.  1.0 means no well of any other
    condition reaches any well of the top condition.
    """
    if met.empty or well.empty:
        return met
    k = KEY
    top = met.set_index(k).top_condition
    res = []
    for key, w in well.groupby(k, observed=True):
        tc = top.get(key, "")
        if not tc or w.group.nunique() < 2:
            res.append({**dict(zip(k, key)), "well_consistency": np.nan,
                        "complete_well_separation": False,
                        "max_single_well_share": np.nan})
            continue
        a = w.loc[w.group == tc, "p_conditional"].dropna().to_numpy()
        b = w.loc[w.group != tc, "p_conditional"].dropna().to_numpy()
        if a.size == 0 or b.size == 0:
            frac, sep = np.nan, False
        else:
            frac = float((a[:, None] > b[None, :]).mean())
            sep = bool(a.min() > b.max())
        tot = w.n.sum()
        res.append({**dict(zip(k, key)), "well_consistency": frac,
                    "complete_well_separation": sep,
                    "max_single_well_share": float(w.n.max() / tot)
                    if tot > 0 else np.nan})
    W = pd.DataFrame(res)

    res = []
    for key, m in movie.groupby(k, observed=True):
        tc = top.get(key, "")
        tot = m.n.sum()
        share = float(m.n.max() / tot) if tot > 0 else np.nan
        if not tc or m.group.nunique() < 2:
            res.append({**dict(zip(k, key)), "movie_consistency": np.nan,
                        "max_single_movie_share": share,
                        "loo_top_vs_rest_min_pp": np.nan,
                        "loo_top_vs_rest_max_pp": np.nan,
                        "loo_sign_stable": False})
            continue
        a = m.loc[m.group == tc, "p_conditional"].dropna().to_numpy()
        b = m.loc[m.group != tc, "p_conditional"].dropna().to_numpy()
        mc = float((a[:, None] > b[None, :]).mean()) if a.size and b.size else np.nan
        # leave one movie out, on either side, of the top-versus-rest gap
        lo = hi = np.nan
        if a.size >= 2 and b.size >= 2:
            sa, sb = a.sum(), b.sum()
            da = (sa - a) / (a.size - 1) - b.mean()
            db = a.mean() - (sb - b) / (b.size - 1)
            d = np.concatenate([da, db]) * 100
            lo, hi = float(np.nanmin(d)), float(np.nanmax(d))
        res.append({**dict(zip(k, key)), "movie_consistency": mc,
                    "max_single_movie_share": share,
                    "loo_top_vs_rest_min_pp": lo,
                    "loo_top_vs_rest_max_pp": hi,
                    "loo_sign_stable": bool(np.isfinite(lo) and np.isfinite(hi)
                                            and lo > 0)})
    M = pd.DataFrame(res)
    return met.merge(W, on=k, how="left").merge(M, on=k, how="left")


def support_flags(met: pd.DataFrame) -> pd.DataFrame:
    """Configurable support thresholds; nothing is dropped, only flagged."""
    S = SUPPORT
    m = met
    m["cluster_support_ok"] = (
        (m.n_trajectories >= S["min_traj_cluster"])
        & (m.n_movies_present_total >= S["min_movies_cluster"])
        & (m.n_wells_present_total >= S["min_wells_cluster"])
        & (m.max_single_movie_share.fillna(1) <= S["max_single_movie_share"])
        & (m.max_single_well_share.fillna(1) <= S["max_single_well_share"]))
    m["population_support_ok"] = (
        (m.min_condition_movies >= S["min_group_movies"])
        & (m.min_condition_denominator >= S["min_group_traj"]))
    m["rare_claim_supported"] = (
        (m.top_condition_n >= S["min_traj_in_enriched"])
        & (m.min_condition_denominator >= S["min_denominator_in_depleted"]))
    m["driven_by_one_movie"] = m.max_single_movie_share.fillna(0) > S[
        "max_single_movie_share"]
    return m


# ------------------------------------------- pattern reproducibility (Task 2)
def pattern_reproducibility(met: pd.DataFrame, fp: pd.DataFrame,
                            pop_a: str, pop_b: str, matched: bool
                            ) -> pd.DataFrame:
    """Compare two populations' fingerprints over their SHARED conditions.

    Vectors containing different condition sets are never compared: both are
    restricted to the intersection first, and the intersection is reported.
    """
    if fp.empty:
        return pd.DataFrame()
    f = fp[fp.population.isin([pop_a, pop_b])].copy()
    f["cluster"] = f.cluster.astype(str)
    ga = set(f.loc[f.population == pop_a, "group"].unique())
    gb = set(f.loc[f.population == pop_b, "group"].unique())
    shared = sorted(ga & gb)
    if len(shared) < 2:
        return pd.DataFrame()
    f = f[f.group.isin(shared)]
    idx = ["family", "model_id", "analysis", "cluster"]
    A = f[f.population == pop_a].pivot_table(index=idx, columns="group",
                                             values="p_equal_well")
    B = f[f.population == pop_b].pivot_table(index=idx, columns="group",
                                             values="p_equal_well")
    common = A.index.intersection(B.index)
    if len(common) == 0:
        return pd.DataFrame()
    A, B = A.loc[common].reindex(columns=shared), B.loc[common].reindex(columns=shared)
    Av, Bv = A.to_numpy(float), B.to_numpy(float)
    ca = Av - np.nanmean(Av, axis=1, keepdims=True)
    cb = Bv - np.nanmean(Bv, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        num = np.nansum(ca * cb, axis=1)
        den = np.sqrt(np.nansum(ca ** 2, axis=1) * np.nansum(cb ** 2, axis=1))
        cos = np.where(den > 0, num / den, np.nan)
    out = pd.DataFrame(index=common).reset_index()
    out["population_a"] = pop_a
    out["population_b"] = pop_b
    out["shared_conditions"] = ";".join(shared)
    out["n_shared_conditions"] = len(shared)
    out["centered_pattern_cosine"] = cos
    out["max_abs_condition_delta_pp"] = np.nanmax(np.abs(Av - Bv), axis=1) * 100
    out["mean_abs_condition_delta_pp"] = np.nanmean(np.abs(Av - Bv), axis=1) * 100
    ta = np.array(shared)[np.nanargmax(np.where(np.isfinite(Av), Av, -np.inf), axis=1)]
    tb = np.array(shared)[np.nanargmax(np.where(np.isfinite(Bv), Bv, -np.inf), axis=1)]
    out["top_condition_a"] = ta
    out["top_condition_b"] = tb
    out["top_condition_agrees"] = ta == tb
    out["pattern_near_flat_a"] = (np.nanmax(Av, axis=1)
                                  - np.nanmin(Av, axis=1)) < 0.02
    out["pattern_near_flat_b"] = (np.nanmax(Bv, axis=1)
                                  - np.nanmin(Bv, axis=1)) < 0.02
    out["cosine_unreliable_near_flat"] = (out.pattern_near_flat_a
                                          | out.pattern_near_flat_b)
    out["acquisition_matched"] = matched
    out["interpretation"] = (
        "matched-acquisition reproducibility" if matched
        else "CONFOUNDED cross-day consistency; acquisition setting varies "
             "with condition, so agreement is not evidence of robustness")
    return out


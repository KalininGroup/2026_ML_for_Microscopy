"""Task 3 - automatic candidate selection.

Seven complementary strategies, each expressing a different notion of what
makes a motion phenotype worth looking at.  Each returns successive Pareto
fronts over its own small set of objectives.  The objectives are never
collapsed into one weighted score.

After ranking, diversity caps are applied greedily so that a single viral
condition, fingerprint representation, clustering algorithm or model cannot
flood a shortlist merely by generating more candidates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (COMMON_MIN_PREVALENCE, DIVERSITY_CAP_PER_STRATEGY,
                     MAX_FRONTS, MAX_PER_STRATEGY, RARE_MAX_PREVALENCE)


def pareto_fronts(df: pd.DataFrame, objectives: list, maximize: list,
                  max_fronts: int = MAX_FRONTS) -> pd.Series:
    """Successive Pareto fronts; 1 is non-dominated, NaN when unrankable.

    A row with a missing objective is excluded rather than imputed, because an
    unavailable measurement is not a bad measurement.
    """
    M = df.reindex(columns=objectives).to_numpy(float).copy()
    for j, mx in enumerate(maximize):
        if not mx:
            M[:, j] = -M[:, j]
    rank = pd.Series(np.nan, index=df.index, dtype=float)
    idx = np.flatnonzero(np.isfinite(M).all(axis=1))
    if idx.size == 0:
        return rank
    V = M[idx]
    remaining = np.ones(len(idx), bool)
    front = 1
    while remaining.any() and front <= max_fronts:
        R = V[remaining]
        pos = np.flatnonzero(remaining)
        ge = (R[:, None, :] >= R[None, :, :]).all(axis=2)
        gt = (R[:, None, :] > R[None, :, :]).any(axis=2)
        sel = pos[~(ge & gt).any(axis=0)]
        if sel.size == 0:
            break
        rank.iloc[idx[sel]] = front
        remaining[sel] = False
        front += 1
    return rank


# ------------------------------------------------------------------ strategies
#: name -> (objectives, maximize, row filter, description)
STRATEGIES = {
    "S1_common_preferential": (
        ["prevalence_range_pp", "range_over_within_well_sd",
         "n_movies_present_total"], [True, True, True], "common",
        "a common phenotype whose prevalence differs markedly between "
        "conditions relative to the variability between wells of the same "
        "condition"),
    "S2_rare_enriched": (
        ["top_vs_rest_log2_ratio_haldane", "top_condition_n",
         "well_consistency"], [True, True, True], "rare",
        "a rare phenotype strongly over-represented in one condition, with "
        "enough observations in that condition to be describable"),
    "S3_apparently_condition_specific": (
        ["biological_specificity_entropy", "top_vs_rest_absolute_pp",
         "min_condition_denominator"], [True, True, True], "specific",
        "a phenotype observed in one condition and not seen in others that "
        "were themselves well sampled; observed zero is not biological "
        "absence"),
    "S4_shared_by_subset": (
        ["preference_gap_pp", "range_over_within_well_sd",
         "n_movies_present_total"], [True, True, True], "subset",
        "a phenotype preferentially shared by a SUBSET of conditions rather "
        "than by one, identified from the largest gap in the sorted "
        "condition vector"),
    "S5_universal_reliable": (
        ["prevalence_min", "neg_relative_range", "n_movies_present_total"],
        [True, True, True], "universal",
        "a technically clean phenotype present at similar prevalence in every "
        "condition: a candidate universal motion mode"),
    "S6_reproducible_pattern": (
        ["centered_pattern_cosine", "prevalence_range_pp",
         "neg_max_abs_condition_delta_pp"], [True, True, True], "reproducible",
        "a multi-condition prevalence pattern that reproduces on the second "
        "session under MATCHED acquisition, over the shared conditions only"),
    "S7_multistate_temporal": (
        ["prevalence_range_pp", "range_over_within_well_sd",
         "min_condition_movies"], [True, True, True], "multistate",
        "a phenotype of the multi-state population whose character is its "
        "transition structure"),
}


def _base_filter(R: pd.DataFrame, min_silhouette: float) -> pd.Series:
    keep = (~R.is_noise_category.fillna(False)
            & R.cluster_support_ok.fillna(False)
            & R.population_support_ok.fillna(False))
    if "silhouette" in R.columns:
        keep &= R.silhouette.isna() | (R.silhouette >= min_silhouette)
    return keep


def _row_filter(R: pd.DataFrame, kind: str) -> pd.Series:
    if kind == "common":
        return R.prevalence_population >= COMMON_MIN_PREVALENCE
    if kind == "rare":
        return ((R.prevalence_population <= RARE_MAX_PREVALENCE)
                & R.rare_claim_supported.fillna(False))
    if kind == "specific":
        return (R.rare_claim_supported.fillna(False)
                & (R.n_conditions_with_zero >= 1)
                & (R.n_preferred_conditions == 1))
    if kind == "subset":
        return ((R.n_preferred_conditions >= 2)
                & (R.n_preferred_conditions < R.n_conditions_evaluated))
    if kind == "universal":
        return (R.universal_phenotype.fillna(False)
                & ~R.technical_quality_flag.fillna(False))
    if kind == "reproducible":
        return (R.centered_pattern_cosine.notna()
                & R.acquisition_matched.fillna(False)
                & ~R.cosine_unreliable_near_flat.fillna(True))
    if kind == "multistate":
        return ((R.analysis == "multi_state")
                & R.temporal_interaction_phenotype.fillna(False))
    return pd.Series(True, index=R.index)


def prepare(met: pd.DataFrame, prof: pd.DataFrame, repro: pd.DataFrame,
            math_quality: pd.DataFrame, population: str) -> pd.DataFrame:
    """Assemble one ranking table for the chosen evaluation population."""
    R = met[met.population == population].copy()
    R["cluster"] = R.cluster.astype(str)
    R["neg_relative_range"] = -R.relative_range
    key = ["family", "model_id", "analysis", "cluster"]

    if len(prof):
        p = prof.copy()
        p["cluster"] = p.cluster.astype(str)
        cols = [c for c in p.columns if c not in R.columns or c in key]
        R = R.merge(p[cols], on=key, how="left")
    for c in ("technical_quality_flag", "temporal_interaction_phenotype"):
        if c not in R.columns:
            R[c] = False

    if len(repro):
        r = repro.copy()
        r["cluster"] = r.cluster.astype(str)
        r = r[r.population_a == population]
        # prefer the acquisition-matched day comparison; a confounded one is
        # kept but flagged, and never satisfies the S6 filter
        r = r.sort_values("acquisition_matched", ascending=False)
        r = r.drop_duplicates(key)
        cols = key + ["centered_pattern_cosine", "max_abs_condition_delta_pp",
                      "mean_abs_condition_delta_pp", "top_condition_agrees",
                      "acquisition_matched", "cosine_unreliable_near_flat",
                      "shared_conditions", "population_b"]
        R = R.merge(r[[c for c in cols if c in r.columns]], on=key, how="left")
    for c in ("centered_pattern_cosine", "max_abs_condition_delta_pp",
              "acquisition_matched", "cosine_unreliable_near_flat"):
        if c not in R.columns:
            R[c] = np.nan
    R["neg_max_abs_condition_delta_pp"] = -R.max_abs_condition_delta_pp

    if len(math_quality):
        q = math_quality.copy()
        cols = ["family", "model_id", "analysis", "silhouette",
                "screening_status", "n_clusters", "davies_bouldin",
                "noise_fraction"]
        q = q[[c for c in cols if c in q.columns]].drop_duplicates(
            ["family", "model_id", "analysis"])
        R = R.merge(q, on=["family", "model_id", "analysis"], how="left")
    return R


def build_shortlist(R: pd.DataFrame, min_silhouette: float = -1.0,
                    caps: dict | None = None) -> pd.DataFrame:
    """Run every strategy; return the ranked, diversity-capped shortlist."""
    caps = caps or DIVERSITY_CAP_PER_STRATEGY
    base = _base_filter(R, min_silhouette)
    out = []
    for name, (objs, mx, kind, desc) in STRATEGIES.items():
        keep = base & _row_filter(R, kind).fillna(False)
        for analysis, g in R[keep].groupby("analysis"):
            if g.empty or not set(objs) <= set(g.columns):
                continue
            fr = pareto_fronts(g, objs, mx)
            d = g.copy()
            d["pareto_front"] = fr.to_numpy()
            d = d[d.pareto_front.notna()]
            if d.empty:
                continue
            d["within_front_rank"] = (d.groupby("pareto_front")[objs[0]]
                                      .rank(ascending=not mx[0], method="min"))
            d = d.sort_values(["pareto_front", "within_front_rank"])
            d = _apply_caps(d, caps).head(MAX_PER_STRATEGY)
            d["strategy"] = name
            d["strategy_description"] = desc
            d["strategy_objectives"] = ";".join(objs)
            out.append(d)
    if not out:
        return pd.DataFrame()
    S = pd.concat(out, ignore_index=True)
    return S.sort_values(["strategy", "analysis", "pareto_front",
                          "within_front_rank"])


def _apply_caps(d: pd.DataFrame, caps: dict) -> pd.DataFrame:
    """Greedy diversity capping in rank order."""
    counts = {k: {} for k in caps}
    keep = []
    for i, row in enumerate(d.itertuples(index=False)):
        ok = True
        for col, cap in caps.items():
            v = getattr(row, col, None)
            if v is None:
                continue
            if counts[col].get(v, 0) >= cap:
                ok = False
                break
        if not ok:
            continue
        for col in caps:
            v = getattr(row, col, None)
            if v is not None:
                counts[col][v] = counts[col].get(v, 0) + 1
        keep.append(i)
    return d.iloc[keep]


def shortlist_summary(S: pd.DataFrame) -> pd.DataFrame:
    if S.empty:
        return pd.DataFrame()
    return (S.groupby(["strategy", "analysis"])
            .agg(n_candidates=("cluster", "size"),
                 n_models=("model_id", "nunique"),
                 n_representations=("representation", "nunique"),
                 n_algorithms=("algorithm", "nunique"),
                 n_families=("family", "nunique"),
                 n_top_conditions=("top_condition", "nunique"),
                 median_range_pp=("prevalence_range_pp", "median"))
            .reset_index())

"""Task 5 - automatic model-level selection.

The question is not "which model has the best silhouette" but "can one or a
few complete partitions recover most of the scientifically interesting motion
phenotypes".  A model is therefore scored on what it *covers*, not on how
finely it cuts: cluster count is reported, and in one of the rankings it is an
objective to be MINIMISED, so a model never gains simply by having more
clusters.

As everywhere else in this package, the criteria are kept as separate Pareto
objectives rather than collapsed into one weighted score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .select import pareto_fronts

MODEL_KEY = ["family", "model_id", "analysis"]

#: name -> (objectives, maximize, description)
MODEL_RANKINGS = {
    "M1_family_coverage": (
        ["n_families_covered", "frac_clusters_supported", "median_silhouette"],
        [True, True, True],
        "covers many distinct phenotype families with well-supported, "
        "mathematically reasonable clusters"),
    "M2_parsimonious_coverage": (
        ["n_families_covered", "neg_n_clusters", "frac_clusters_clean"],
        [True, True, True],
        "covers many families with FEW clusters: cluster count is minimised, "
        "so a finer partition is not rewarded for being finer"),
    "M3_biological_differentiation": (
        ["median_prevalence_range_pp", "mean_well_consistency",
         "n_distinct_top_conditions"],
        [True, True, True],
        "its clusters differentiate the conditions strongly, consistently "
        "across wells, and not all in favour of the same condition"),
    "M4_internally_distinct": (
        ["neg_internal_profile_redundancy", "median_silhouette",
         "frac_clusters_supported"],
        [True, True, True],
        "its clusters are physically distinct from one another rather than "
        "slices of one continuum"),
    "M5_technically_clean": (
        ["frac_clusters_clean", "n_families_covered", "mean_movie_consistency"],
        [True, True, True],
        "few of its clusters are built from short, gappy or badly fitted "
        "trajectories"),
}


def internal_profile_redundancy(prof: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Mean pairwise motion-profile correlation among a model's own clusters.

    Clusters of one model are disjoint by construction, so membership overlap
    is uninformative here; physical similarity is what reveals a partition
    that has merely sliced a continuum.
    """
    rows = []
    for key, g in prof.groupby(MODEL_KEY, observed=True):
        V = g.reindex(columns=cols).to_numpy(float)
        V = V[:, np.isfinite(V).all(axis=0)]
        if V.shape[0] < 2 or V.shape[1] < 3:
            rows.append({**dict(zip(MODEL_KEY, key)),
                         "internal_profile_redundancy": np.nan})
            continue
        Z = (V - V.mean(0)) / np.where(V.std(0) > 0, V.std(0), 1)
        C = np.corrcoef(Z)
        iu = np.triu_indices(C.shape[0], 1)
        rows.append({**dict(zip(MODEL_KEY, key)),
                     "internal_profile_redundancy": float(np.nanmean(np.abs(C[iu])))})
    return pd.DataFrame(rows)


def model_table(R: pd.DataFrame, catalogue_members: pd.DataFrame,
                prof: pd.DataFrame, profile_cols: list) -> pd.DataFrame:
    """One row per model, on the primary evaluation population."""
    d = R.copy()
    d["cluster"] = d.cluster.astype(str)
    d = d[~d.is_noise_category.fillna(False)]
    g = d.groupby(MODEL_KEY, observed=True)
    T = g.agg(
        n_clusters_evaluated=("cluster", "nunique"),
        frac_clusters_supported=("cluster_support_ok", "mean"),
        frac_clusters_clean=("technical_quality_flag",
                             lambda s: float((~s.fillna(False)).mean())),
        median_prevalence_range_pp=("prevalence_range_pp", "median"),
        max_prevalence_range_pp=("prevalence_range_pp", "max"),
        median_range_over_within_sd=("range_over_within_well_sd", "median"),
        mean_well_consistency=("well_consistency", "mean"),
        mean_movie_consistency=("movie_consistency", "mean"),
        n_distinct_top_conditions=("top_condition", "nunique"),
        n_universal_clusters=("universal_phenotype", "sum"),
        n_rare_clusters=("rare_phenotype", "sum"),
        median_silhouette=("silhouette", "median"),
        screening_status=("screening_status", "first"),
        representation=("representation", "first"),
        algorithm=("algorithm", "first"),
        k=("k", "first"),
    ).reset_index()
    T["neg_n_clusters"] = -T.n_clusters_evaluated

    if len(catalogue_members):
        cm = catalogue_members.copy()
        cm["cluster"] = cm.cluster.astype(str)
        cov = (cm.groupby(MODEL_KEY, observed=True)
               .agg(n_families_covered=("phenotype_family_id", "nunique"),
                    n_shortlisted_clusters=("cluster", "nunique")).reset_index())
        T = T.merge(cov, on=MODEL_KEY, how="left")
    T["n_families_covered"] = T.get("n_families_covered",
                                    pd.Series(0, index=T.index)).fillna(0)
    T["n_shortlisted_clusters"] = T.get("n_shortlisted_clusters",
                                        pd.Series(0, index=T.index)).fillna(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        T["families_per_cluster"] = (T.n_families_covered
                                     / T.n_clusters_evaluated.replace(0, np.nan))

    ir = internal_profile_redundancy(prof, profile_cols)
    T = T.merge(ir, on=MODEL_KEY, how="left")
    T["neg_internal_profile_redundancy"] = -T.internal_profile_redundancy
    return T


def rank_models(T: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, (objs, mx, desc) in MODEL_RANKINGS.items():
        for analysis, g in T.groupby("analysis"):
            if not set(objs) <= set(g.columns):
                continue
            fr = pareto_fronts(g, objs, mx, max_fronts=3)
            d = g.copy()
            d["pareto_front"] = fr.to_numpy()
            d = d[d.pareto_front.notna()]
            if d.empty:
                continue
            d["ranking"] = name
            d["ranking_objectives"] = ";".join(objs)
            d["ranking_description"] = desc
            d["within_front_rank"] = (d.groupby("pareto_front")[objs[0]]
                                      .rank(ascending=False, method="min"))
            out.append(d)
    if not out:
        return pd.DataFrame()
    K = pd.concat(out, ignore_index=True)
    return K.sort_values(["ranking", "analysis", "pareto_front",
                          "within_front_rank"])


def model_shortlist(K: pd.DataFrame, per_ranking: int = 4) -> pd.DataFrame:
    """A small cross-criterion shortlist: top of every front-1 in each ranking."""
    if K.empty:
        return pd.DataFrame()
    top = (K[K.pareto_front == 1]
           .sort_values(["ranking", "analysis", "within_front_rank"])
           .groupby(["ranking", "analysis"]).head(per_ranking))
    agg = (top.groupby(MODEL_KEY + ["representation", "algorithm", "k"],
                       observed=True)
           .agg(n_rankings=("ranking", "nunique"),
                rankings=("ranking", lambda s: "+".join(sorted(set(s)))),
                n_families_covered=("n_families_covered", "first"),
                n_clusters_evaluated=("n_clusters_evaluated", "first"),
                median_silhouette=("median_silhouette", "first"),
                frac_clusters_clean=("frac_clusters_clean", "first"),
                median_prevalence_range_pp=("median_prevalence_range_pp", "first"),
                internal_profile_redundancy=("internal_profile_redundancy", "first"))
           .reset_index())
    return agg.sort_values(["n_rankings", "n_families_covered"],
                           ascending=False)

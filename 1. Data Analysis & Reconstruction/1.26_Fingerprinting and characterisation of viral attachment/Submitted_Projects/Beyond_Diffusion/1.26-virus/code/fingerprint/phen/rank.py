"""Complementary candidate rankings and Pareto fronts (request B7).

The criteria are deliberately NOT collapsed into one weighted score. Six
rankings are produced, each expressing a different notion of what makes a
motion phenotype interesting, and each returns successive Pareto fronts rather
than only the non-dominated rank-1 set.

Global and multi-state models are ranked separately, and each biological
contrast is ranked separately: a cluster is never compared against a cluster
discovered in a different contrast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (COMMON_MIN_PREVALENCE, RARE_MAX_PREVALENCE, SUPPORT)


def pareto_fronts(df: pd.DataFrame, objectives: list[str],
                  maximize: list[bool], max_fronts: int = 10) -> pd.Series:
    """Successive Pareto fronts; 1 is non-dominated. NaN objective -> no rank.

    A row with a missing objective is excluded rather than imputed, because an
    unavailable measurement is not a zero.
    """
    M = df[objectives].to_numpy(float).copy()
    for j, mx in enumerate(maximize):
        if not mx:
            M[:, j] = -M[:, j]
    ok = np.isfinite(M).all(axis=1)
    rank = pd.Series(np.nan, index=df.index, dtype="float")
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return rank
    V = M[idx]
    remaining = np.ones(len(idx), bool)
    front = 1
    while remaining.any() and front <= max_fronts:
        R = V[remaining]
        pos = np.flatnonzero(remaining)
        # i is dominated if some j is >= on all objectives and > on one
        ge = (R[:, None, :] >= R[None, :, :]).all(axis=2)
        gt = (R[:, None, :] > R[None, :, :]).any(axis=2)
        dominated = (ge & gt).any(axis=0)
        sel = pos[~dominated]
        if sel.size == 0:
            break
        rank.iloc[idx[sel]] = front
        remaining[sel] = False
        front += 1
    return rank


def _base_filter(C: pd.DataFrame) -> pd.Series:
    """Rows eligible to be ranked at all."""
    return (C.comparison_available.fillna(False)
            & ~C.is_noise_category.fillna(False)
            & C.group_support_ok.fillna(False)
            & C.cluster_support_ok.fillna(False))


RANKINGS = {
    # name: (objectives, maximize, extra row filter, description)
    "A_absolute_enrichment": (
        ["abs_diff_well_pp", "neg_pooled_within_sd", "min_group_movies"],
        [True, True, True], None,
        "large absolute prevalence difference, low within-condition well "
        "variability, adequate observational support"),
    "B_rare_enrichment": (
        ["abs_log2_ratio", "min_cluster_n", "n_movies_present_min"],
        [True, True, True], "rare",
        "strong relative enrichment of a rare phenotype with adequate counts "
        "and support from several movies and wells"),
    "C_reproducible_contrast": (
        ["min_abs_delta_pp", "neg_magnitude_difference", "well_consistency_min"],
        [True, True, True], "both_days",
        "same contrast direction on both days, large minimum absolute "
        "contrast, similar magnitude between days"),
    "D_well_consistent": (
        ["frac_well_pairs_same_direction", "abs_diff_well_over_sd",
         "n_movies_present_min"],
        [True, True, True], None,
        "consistent cross-condition well ordering and a large difference "
        "relative to within-condition well variability"),
    "E_acquisition_robust": (
        ["abs_diff_well_pp", "neg_acquisition_sensitivity_pp", "n_strata_consistent"],
        [True, True, True], None,
        "large biological enrichment with a small acquisition-associated "
        "prevalence change and consistency across shared acquisition strata"),
    "F_multistate_specific": (
        ["abs_diff_well_pp", "p_of_parent_population_mean", "min_group_movies"],
        [True, True, True], "multistate",
        "strong enrichment among multi-state trajectories with adequate "
        "unconditional prevalence and observational support"),
}


def prepare_ranking_inputs(C: pd.DataFrame, repro: pd.DataFrame,
                           acq: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
    """Derive the ranking objectives from the contrast table."""
    R = C.copy()
    R["neg_pooled_within_sd"] = -R.pooled_within_condition_well_sd * 100
    R["min_group_movies"] = R[["n_movies_A", "n_movies_B"]].min(axis=1)
    R["min_cluster_n"] = R[["n_A", "n_B"]].min(axis=1)
    R["max_cluster_n"] = R[["n_A", "n_B"]].max(axis=1)
    R["abs_log2_ratio"] = R.log2_prevalence_ratio_haldane.abs()
    R["abs_diff_well_over_sd"] = R.diff_well_over_within_sd.abs()
    R["population_prevalence"] = (
        (R.n_A + R.n_B) / (R.denominator_A + R.denominator_B))

    sup = support.set_index(["model_id", "cluster"])
    key = pd.MultiIndex.from_frame(R[["model_id", "cluster"]])
    for c in ("n_movies_present", "n_wells_present", "max_single_movie_share",
              "prevalence_population", "prevalence_of_parent_population"):
        R[c] = sup[c].reindex(key).to_numpy()
    R["n_movies_present_min"] = R[["n_movies_present", "min_group_movies"]].min(axis=1)
    R["p_of_parent_population_mean"] = (
        R[["p_A_of_parent_population", "p_B_of_parent_population"]].mean(axis=1))

    # ---- reproducibility objectives
    if len(repro):
        # One row per cluster/contrast: prefer the acquisition-matched day
        # comparison; fall back to the unrestricted one, which stays flagged
        # so that a consistent direction there is not read as acquisition
        # robustness.
        rp = repro.copy()
        if "day_regime" in rp.columns:
            rp["_pref"] = (rp.day_regime == "common_setting").astype(int)
            rp = (rp.sort_values("_pref", ascending=False)
                    .drop_duplicates(["model_id", "contrast", "cluster"]))
        rp = rp.set_index(["model_id", "contrast", "cluster"])
        k2 = pd.MultiIndex.from_frame(R[["model_id", "contrast", "cluster"]])
        for c in ("min_abs_delta_pp", "abs_magnitude_difference_pp",
                  "direction_agrees", "contrast_vector_cosine",
                  "acquisition_matched_both_days", "day_regime",
                  "delta_D1_pp", "delta_D2_pp",
                  "cosine_unreliable_near_zero_vectors"):
            R[c] = rp[c].reindex(k2).to_numpy() if c in rp.columns else np.nan
        # when every day comparison in this population is structurally
        # unavailable the stub rows carry only the descriptive columns, so the
        # numeric ones must be requested defensively rather than assumed
        if {"well_consistent_D1", "well_consistent_D2"} <= set(rp.columns):
            R["well_consistency_min"] = np.fmin(
                rp["well_consistent_D1"].reindex(k2).to_numpy(),
                rp["well_consistent_D2"].reindex(k2).to_numpy())
        else:
            R["well_consistency_min"] = np.nan
        R["neg_magnitude_difference"] = -R.abs_magnitude_difference_pp
    else:
        for c in ("min_abs_delta_pp", "abs_magnitude_difference_pp",
                  "direction_agrees", "contrast_vector_cosine",
                  "well_consistency_min", "neg_magnitude_difference",
                  "acquisition_matched_both_days",
                  "cosine_unreliable_near_zero_vectors"):
            R[c] = np.nan

    # ---- acquisition sensitivity objective
    # In the S24 population the within-D1 Wuhan S33-versus-S24 contrast cannot
    # be formed at all, because S33 is deliberately excluded from the training
    # population.  Every acquisition-sensitivity row is then an unavailable
    # stub carrying no numeric columns; the objective is reported as missing
    # rather than substituted with zero.
    if len(acq) and "diff_trajectory_pp" in acq.columns:
        aq = (acq[acq.scope == "pooled_W1_W2"]
              .set_index(["model_id", "cluster"]).diff_trajectory_pp.abs())
        R["acquisition_sensitivity_pp"] = aq.reindex(key).to_numpy()
    else:
        R["acquisition_sensitivity_pp"] = np.nan
    R["neg_acquisition_sensitivity_pp"] = -R.acquisition_sensitivity_pp
    R["enrichment_over_acquisition_sensitivity"] = (
        R.abs_diff_well_pp / R.acquisition_sensitivity_pp.replace(0, np.nan))

    # ---- consistency across shared acquisition strata
    st = R[R.regime.str.startswith("stratum_")]
    if len(st):
        agg = st.groupby(["model_id", "contrast", "cluster"]).agg(
            n_strata=("regime", "nunique"),
            n_strata_same_sign=("diff_well_pp",
                                lambda s: int(np.nanmax([(s > 0).sum(), (s < 0).sum()]))))
        k3 = pd.MultiIndex.from_frame(R[["model_id", "contrast", "cluster"]])
        R["n_strata"] = agg.n_strata.reindex(k3).to_numpy()
        R["n_strata_consistent"] = agg.n_strata_same_sign.reindex(k3).to_numpy()
    else:
        R["n_strata"] = np.nan
        R["n_strata_consistent"] = np.nan
    R["n_strata_consistent"] = R.n_strata_consistent.fillna(1.0)
    return R


def _row_filter(R: pd.DataFrame, extra) -> pd.Series:
    keep = _base_filter(R)
    if extra == "rare":
        keep &= R.population_prevalence <= RARE_MAX_PREVALENCE
    elif extra == "both_days":
        keep &= R.direction_agrees.fillna(False)
    elif extra == "multistate":
        keep &= R.analysis == "multi_state"
    return keep


def build_rankings(R: pd.DataFrame, regime: str = "common_setting") -> pd.DataFrame:
    """Apply every ranking inside each (analysis, contrast) group."""
    out = []
    sub0 = R[R.regime == regime]
    for name, (objs, mx, extra, desc) in RANKINGS.items():
        keep = _row_filter(sub0, extra)
        S = sub0[keep]
        if S.empty:
            continue
        for (analysis, contrast), g in S.groupby(["analysis", "contrast"]):
            if not set(objs) <= set(g.columns):
                continue
            fr = pareto_fronts(g, objs, mx)
            d = g.copy()
            d["ranking"] = name
            d["ranking_description"] = desc
            d["ranking_objectives"] = ";".join(objs)
            d["pareto_front"] = fr.to_numpy()
            # a readable within-front ordering by the first objective
            d["within_front_rank"] = (
                d.groupby("pareto_front")[objs[0]]
                 .rank(ascending=not mx[0], method="min"))
            out.append(d[d.pareto_front.notna()])
    if not out:
        return pd.DataFrame()
    K = pd.concat(out, ignore_index=True)
    return K.sort_values(["ranking", "analysis", "contrast", "pareto_front",
                          "within_front_rank"])


# ------------------------------------------------- categorical candidates B5
def categorise(R: pd.DataFrame, regime: str = "common_setting") -> pd.DataFrame:
    """Flag each cluster/contrast against the seven candidate categories."""
    S = R[R.regime == regime].copy()
    keep = _base_filter(S)
    S["passes_base_support"] = keep
    S["cat1_common_preferential"] = (
        keep & (S.population_prevalence >= COMMON_MIN_PREVALENCE)
        & (S.abs_diff_well_pp >= 5.0))
    S["cat2_rare_enriched"] = (
        keep & (S.population_prevalence <= RARE_MAX_PREVALENCE)
        & (S.abs_log2_ratio >= 1.0))
    S["cat3_apparently_condition_specific"] = (
        keep & (S.zero_prevalence_A | S.zero_prevalence_B)
        & (S[["n_A", "n_B"]].max(axis=1) >= SUPPORT["min_traj_cluster"]))
    S["cat4_reproducible_signed_contrast"] = (
        keep & S.direction_agrees.fillna(False) & (S.min_abs_delta_pp >= 2.0))
    S["cat5_well_consistent"] = (
        keep & (S.frac_well_pairs_same_direction >= 0.999)
        & (S[["n_wells_A", "n_wells_B"]].min(axis=1) >= 2))
    S["cat6_multistate_specific"] = (
        keep & (S.analysis == "multi_state") & (S.abs_diff_well_pp >= 3.0))
    # category 7 (temporal interaction) is assigned from the physical/temporal
    # profile, not from prevalence; it is filled in by phen.profiles
    S["cat7_temporal_interaction"] = False
    cats = category_columns(S)
    S["n_categories"] = S[cats].sum(axis=1)
    S["categories"] = S[cats].apply(
        lambda r: "+".join(c for c in cats if r[c]), axis=1)
    return S


def category_columns(df: pd.DataFrame) -> list:
    """The boolean cat1..cat7 flags.

    Matched on ``cat<digit>_`` rather than on the ``cat`` prefix, so the
    derived string column ``categories`` is never swept in and summed.
    """
    return [c for c in df.columns
            if len(c) > 4 and c.startswith("cat") and c[3].isdigit()
            and c[4] == "_"]

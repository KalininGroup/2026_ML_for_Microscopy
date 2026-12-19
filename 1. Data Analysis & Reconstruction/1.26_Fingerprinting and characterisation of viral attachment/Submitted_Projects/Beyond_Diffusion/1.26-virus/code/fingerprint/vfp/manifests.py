"""Primary and extended fingerprint feature manifests.

A manifest is an explicit, saveable specification of every column entering a
representation: its block, its conceptual descriptor group, its transformation
and its role.  Nothing is selected implicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal

import pandas as pd

from .config import STATES

Role = Literal["numeric", "composition", "categorical"]


@dataclass(frozen=True)
class FeatureSpec:
    column: str                 # column name in the augmented/derived tables
    block: str                  # F1 / F2 / F3
    group: str                  # conceptual descriptor group (for weighting)
    transform: str              # identity | log | log1p | asinh | signed_log1p | sqrt | yeo-johnson
    role: Role = "numeric"
    note: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------- PRIMARY
PRIMARY_F1 = [
    FeatureSpec("D_effective_100ms", "F1", "mobility", "log",
                note="primary mobility descriptor; robust to temporal downsampling"),
    FeatureSpec("alpha_nonnegative", "F1", "diffusion_scaling", "identity",
                note="constrained anomalous exponent, >= 0"),
    FeatureSpec("radius_gyration_um", "F1", "spatial_extent", "log",
                note="spatial exploration; duration dependent by construction"),
    FeatureSpec("asymmetry_wagner", "F1", "geometry", "log1p",
                note="anisotropy of the observed position distribution; >= 0"),
    FeatureSpec("displacement_autocorr_normalized", "F1", "directionality", "identity",
                note="bounded in [-1, 1]; sign preserved"),
    FeatureSpec("trajectory_complexity_index", "F1", "complexity", "identity",
                note="finite-sample estimator; values > 2 occur"),
]

PRIMARY_F2 = [
    FeatureSpec("time_frac_immobile", "F2", "occupancy", "sqrt", role="composition"),
    FeatureSpec("time_frac_confined", "F2", "occupancy", "sqrt", role="composition"),
    FeatureSpec("time_frac_free", "F2", "occupancy", "sqrt", role="composition"),
    FeatureSpec("time_frac_directed", "F2", "occupancy", "sqrt", role="composition"),
    FeatureSpec("occupancy_entropy", "F2", "occupancy_diversity", "identity",
                note="derived from the same composition; tested with and without"),
    FeatureSpec("global_D_dcmss_gap_aware_time_weighted_mean", "F2", "state_mobility", "log",
                note="unit-corrected, gap-aware segment D, time weighted"),
    FeatureSpec("global_mss_slope_median", "F2", "state_scaling", "identity"),
]

PRIMARY_F3 = [
    FeatureSpec("switching_rate_per_s", "F3", "switching", "log1p",
                note="corrected: merged-run changes per second; zero-inflated"),
    FeatureSpec("longest_run_fraction", "F3", "persistence", "identity",
                note="bounded in (0, 1]"),
    FeatureSpec("first_state", "F3", "boundary_state", "identity", role="categorical"),
    FeatureSpec("final_state", "F3", "boundary_state", "identity", role="categorical"),
    FeatureSpec("half_mobility_change_normalized", "F3", "mobility_change", "identity",
                note="bounded in [-1, 1]; sign preserved; ~98.9% available"),
]

# -------------------------------------------------------------------- EXTENDED
# Extended = primary + complementary descriptors. Substitutions (replacing a
# primary descriptor) are handled by dedicated variant builders, not here.
EXTENDED_F1_EXTRA = [
    FeatureSpec("D_ratio_200_over_100ms", "F1", "mobility_timescale", "log",
                note="mobility ratio between two physical lags; complements magnitude"),
    FeatureSpec("mss_slope", "F1", "diffusion_scaling", "identity",
                note="independently computed moment scaling spectrum slope"),
    FeatureSpec("turn_circular_variance", "F1", "directionality", "identity",
                note="angular dispersion; complements the vector autocorrelation"),
    FeatureSpec("step_cv_robust", "F1", "step_variability", "log1p",
                note="IQR/median of step length; robust to extremes"),
    FeatureSpec("step_skew", "F1", "step_shape", "identity",
                note="asymmetry of the step-length distribution"),
]

EXTENDED_F2_EXTRA = [
    FeatureSpec("immobile_D_dcmss_gap_aware_occupancy_weighted", "F2", "state_mobility_contrib",
                "log1p", note="occupancy-weighted mobility contribution; 0 if state absent"),
    FeatureSpec("confined_D_dcmss_gap_aware_occupancy_weighted", "F2", "state_mobility_contrib",
                "log1p"),
    FeatureSpec("free_D_dcmss_gap_aware_occupancy_weighted", "F2", "state_mobility_contrib",
                "log1p"),
    FeatureSpec("directed_D_dcmss_gap_aware_occupancy_weighted", "F2", "state_mobility_contrib",
                "log1p"),
]

EXTENDED_F3_EXTRA = [
    FeatureSpec("n_toward_immobile", "F3", "transition_direction", "log1p",
                note="grouped transitions into the immobile state"),
    FeatureSpec("n_away_immobile", "F3", "transition_direction", "log1p"),
    FeatureSpec("n_immediate_reversals", "F3", "transition_direction", "log1p"),
    FeatureSpec("first_state_duration_s", "F3", "boundary_duration", "log",
                note="censored by observation start"),
    FeatureSpec("last_state_duration_s", "F3", "boundary_duration", "log",
                note="censored by observation end"),
    FeatureSpec("third_mobility_change_normalized", "F3", "mobility_change", "identity",
                note="alternative window definition; lower availability"),
]

TRANSITION_COLUMNS = [
    f"transition_{a}_to_{b}_per_s"
    for a in ["immobile", "confined", "free", "directed"]
    for b in ["immobile", "confined", "free", "directed"] if a != b
]
EXTENDED_F3_TRANSITIONS = [
    FeatureSpec(c, "F3", "transition_detail", "log1p",
                note="12 directed transition rates; sum equals the total switching rate")
    for c in TRANSITION_COLUMNS
]


# ----------------------------------------------------------------- assembly
def primary(block: str) -> list[FeatureSpec]:
    return {"F1": PRIMARY_F1, "F2": PRIMARY_F2, "F3": PRIMARY_F3}[block]


def extended(block: str, transitions: str = "grouped") -> list[FeatureSpec]:
    """Extended manifest for one block.

    ``transitions`` applies to F3 only: 'grouped' keeps the aggregated
    direction counts; 'detailed' replaces the total switching rate with the 12
    transition-specific rates (they sum to it, so keeping both duplicates).
    """
    if block == "F1":
        return PRIMARY_F1 + EXTENDED_F1_EXTRA
    if block == "F2":
        return PRIMARY_F2 + EXTENDED_F2_EXTRA
    if block == "F3":
        base = PRIMARY_F3 + EXTENDED_F3_EXTRA
        if transitions == "detailed":
            base = [s for s in base if s.column != "switching_rate_per_s"]
            return base + EXTENDED_F3_TRANSITIONS
        return base
    raise ValueError(block)


def manifest_frame(specs: list[FeatureSpec], representation: str) -> pd.DataFrame:
    df = pd.DataFrame([s.as_dict() for s in specs])
    df.insert(0, "representation", representation)
    return df


def combo_specs(blocks: str, level: str = "primary", **kw) -> list[FeatureSpec]:
    """Specs for a fingerprint combination such as 'F1+F3'."""
    get = primary if level == "primary" else (lambda b: extended(b, **kw))
    out: list[FeatureSpec] = []
    for b in blocks.split("+"):
        out.extend(get(b))
    return out


COMBINATIONS = ["F1", "F2", "F3", "F1+F2", "F1+F3", "F2+F3", "F1+F2+F3"]


# ------------------------------------------------- redundancy-reduced variant
#
# Standard of evidence (fixed in stage 9 after the first implementation was
# found to be wrong):
#
#   A descriptor is dropped only if
#     (i)  the counterpart it duplicates is ACTUALLY PRESENT in the selected
#          representation -- `requires` lists the columns that must all be
#          there, so nothing is removed from, say, F2+F3 because of a
#          counterpart that lives in F1; and
#     (ii) the redundancy is either an exact mathematical dependency, or it
#          holds at |Spearman| >= 0.90 in EVERY examined subpopulation
#          (all trajectories, multi-state only, single-state only).
#
# Condition (ii) exists because pooled correlation is misleading for this
# dataset: 81.8% of trajectories are single-state and collapse onto a single
# point in several descriptor pairs, manufacturing near-perfect pooled
# correlations that vanish within the trajectories that actually vary.
# Measured values are in preprocessing/conditional_redundancy_evidence.csv.
#
# Drops WITHDRAWN under this standard, with the evidence that withdrew them:
#   switching_rate_per_s   pooled -0.992 vs -0.428 among multi-state
#                          trajectories: not interchangeable with
#                          longest_run_fraction where either actually varies.
#   *_D_dcmss_gap_aware_occupancy_weighted (all four states)
#                          pooled +0.93..+1.00 against their own occupancy,
#                          but +0.052 (immobile), +0.605 (free), +0.662
#                          (confined), +0.896 (directed) within trajectories
#                          where the state is present. The pooled value is an
#                          artefact of the structural zero.
#   mss_slope              pooled +0.896 and only +0.732 among multi-state
#                          trajectories: below the 0.90 bar in a subpopulation.

REDUNDANCY_DROPS = {
    "occupancy_entropy": {
        "duplicates": "time_frac_* composition",
        "requires": [f"time_frac_{s}" for s in STATES],
        "spearman_pooled": 1.00,
        "spearman_worst_subpopulation": 1.00,
        "kind": "exact mathematical dependency",
        "reason": "the Shannon entropy of the four time fractions, reproduced "
                  "from them to 1.7e-16; it cannot add information once the "
                  "full composition is in the representation",
    },
    "global_D_dcmss_gap_aware_time_weighted_mean": {
        "duplicates": "D_effective_100ms",
        "requires": ["D_effective_100ms"],
        "spearman_pooled": 0.987,
        "spearman_worst_subpopulation": 0.986,
        "kind": "empirical, stable across subpopulations",
        "reason": "the same mobility measured twice (0.987 pooled, 0.986 in "
                  "both the single- and multi-state subpopulations); the F1 "
                  "version is kept because it is four times more robust under "
                  "temporal downsampling (RMSE/IQR 0.043 vs 0.188)",
    },
}

# The extended manifest adds no further qualifying drops: every additional
# candidate examined failed condition (ii).
EXTENDED_REDUNDANCY_DROPS = dict(REDUNDANCY_DROPS)

WITHDRAWN_DROPS = {
    "switching_rate_per_s": {
        "duplicates": "longest_run_fraction", "spearman_pooled": -0.992,
        "spearman_worst_subpopulation": -0.428,
        "reason": "pooled correlation is produced by the 81.8% of "
                  "trajectories sitting at the single point (0, 1); among "
                  "trajectories that switch, the two descriptors differ"},
    "mss_slope": {
        "duplicates": "global_mss_slope_median", "spearman_pooled": 0.896,
        "spearman_worst_subpopulation": 0.732,
        "reason": "below the 0.90 bar among multi-state trajectories"},
    **{f"{s}_D_dcmss_gap_aware_occupancy_weighted": {
        "duplicates": f"time_frac_{s}", "spearman_pooled": p,
        "spearman_worst_subpopulation": w,
        "reason": "the pooled correlation is an artefact of the structural "
                  "zero; where the state is present the weighted mobility "
                  "carries separate information"}
       for s, p, w in [("immobile", 0.943, 0.052), ("confined", 0.994, 0.662),
                       ("free", 0.932, 0.605), ("directed", 1.000, 0.896)]},
}


def reduce_redundancy(specs: list[FeatureSpec], level: str = "primary"
                      ) -> tuple[list[FeatureSpec], list[str]]:
    """Drop a near-duplicate only when its counterpart is actually present.

    Returns the kept specs and the list of removed column names (empty when
    the representation contains none of the qualifying pairs, in which case
    the reduced variant is identical to the full one).
    """
    drops = REDUNDANCY_DROPS if level == "primary" else EXTENDED_REDUNDANCY_DROPS
    present = {s.column for s in specs}
    removed = [c for c, d in drops.items()
               if c in present and set(d["requires"]).issubset(present - {c})]
    kept = [s for s in specs if s.column not in removed]
    return kept, removed


def drops_frame(level: str = "primary") -> pd.DataFrame:
    drops = REDUNDANCY_DROPS if level == "primary" else EXTENDED_REDUNDANCY_DROPS
    rows = [{"level": level, "status": "applied", "column": c,
             "duplicates": d["duplicates"], "requires": ";".join(d["requires"]),
             "spearman_pooled": d["spearman_pooled"],
             "spearman_worst_subpopulation": d["spearman_worst_subpopulation"],
             "kind": d["kind"], "reason": d["reason"]}
            for c, d in drops.items()]
    rows += [{"level": level, "status": "withdrawn", "column": c,
              "duplicates": d["duplicates"], "requires": "",
              "spearman_pooled": d["spearman_pooled"],
              "spearman_worst_subpopulation": d["spearman_worst_subpopulation"],
              "kind": "failed the subpopulation criterion", "reason": d["reason"]}
             for c, d in WITHDRAWN_DROPS.items()]
    return pd.DataFrame(rows)


def reduction_plan() -> pd.DataFrame:
    """Which columns the corrected rule removes from each representation."""
    rows = []
    for level in ("primary", "extended"):
        for combo in COMBINATIONS:
            specs = combo_specs(combo, level)
            kept, removed = reduce_redundancy(specs, level)
            rows.append({"level": level, "combination": combo,
                         "n_before": len(specs), "n_after": len(kept),
                         "removed": ";".join(removed) if removed else "(none)",
                         "reduced_differs_from_full": bool(removed)})
    return pd.DataFrame(rows)

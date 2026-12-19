"""Configuration for automatic multi-condition motion phenotype discovery.

The evaluation populations are defined once, here, and every downstream
calculation refers to them by key.  A population is a *comparable* set of
movies: a set in which the biological conditions can be contrasted without a
known technical factor varying with them.  Populations that are known to be
confounded are still evaluated -- they carry information -- but they are
flagged, and they are never merged with a matched population.
"""
from __future__ import annotations

import os

for _v in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "VECLIB_MAXIMUM"):
    os.environ.setdefault(f"{_v}_NUM_THREADS", "1")

from pathlib import Path

PROJECT = Path(r"C:\PROJECT_ROOT")
CLEANED = PROJECT / "cleaned_data"
FULL = CLEANED / "feature_clustering_full_primary_v1"
S24 = CLEANED / "feature_clustering_S24_primary_v1"
OUT = CLEANED / "automatic_motion_phenotype_discovery_v1"

#: the two model families.  Both are evaluated on the same populations
#: wherever representation-specific eligibility permits.
FAMILIES = {
    "FULL": FULL,   # fitted on all 77,184 trajectories
    "S24": S24,     # fitted on the 29,916 homogeneous-acquisition trajectories
}

NOISE = "noise"
#: HDBSCAN stores unassigned points as the integer -1 in the saved label
#: files; the string "noise" only appears in tables written by the earlier
#: pipeline.  Both must be recognised, or -1 is silently treated as a cluster.
NOISE_LABELS = {"noise", "-1"}

#: short condition labels used in every table and figure
CONDITION_LABEL = {
    "SARS-CoV-2 | Wuhan (ancestral) | na": "Wuhan",
    "SARS-CoV-2 | Omicron BA.1 | na": "Omicron",
    "NL63 | NL63 | active": "NL63_active",
    "NL63 | NL63 | inactive": "NL63_inactive",
}

# ---------------------------------------------------------------- populations
#: Each entry:
#:   filters   -> column/value constraints (value may be a list)
#:   matched   -> True when no known technical factor varies with condition
#:   note      -> printed with every table that uses the population
POPULATIONS = {
    "P1_Calu3_D1_S24": dict(
        label="Calu-3, day 1, 23.9 ms (primary)",
        filters={"cell_line": "Calu-3", "replicate": "D1", "setting": "S24"},
        matched=True, primary=True,
        note="Primary evaluation population: one cell line, one session, one "
             "acquisition setting, all four viral conditions. Caveat: the two "
             "Wuhan wells differ in acquisition window (W1 = 30 min, W2 = t0) "
             "whereas the other three conditions contribute both windows."),
    "P2_Calu3_D1_S24_t0": dict(
        label="Calu-3, day 1, 23.9 ms, t0 only",
        filters={"cell_line": "Calu-3", "replicate": "D1", "setting": "S24",
                 "acq_window": "t0"},
        matched=True, primary=False,
        note="Also matched on acquisition window. Wuhan collapses to a SINGLE "
             "well here, so within-condition well variability is undefined "
             "for Wuhan and is reported as missing, never as zero."),
    "P3_Calu3_D2_all_settings": dict(
        label="Calu-3, day 2, all settings (CONFOUNDED)",
        filters={"cell_line": "Calu-3", "replicate": "D2"},
        matched=False, primary=False,
        note="ACQUISITION-CONFOUNDED. On day 2 each condition was acquired at "
             "a different setting (NL63-active and Omicron at S20, "
             "NL63-inactive and Wuhan at S24). A prevalence difference here "
             "cannot be separated from an acquisition difference."),
    "P4a_Calu3_D2_S24": dict(
        label="Calu-3, day 2, 23.9 ms",
        filters={"cell_line": "Calu-3", "replicate": "D2", "setting": "S24"},
        matched=True, primary=False,
        note="Matched, but Omicron is absent entirely and NL63-active is a "
             "single well (3 movies, 262 trajectories)."),
    "P4b_Calu3_D2_S20": dict(
        label="Calu-3, day 2, 20.0 ms",
        filters={"cell_line": "Calu-3", "replicate": "D2", "setting": "S20"},
        matched=True, primary=False,
        note="Matched, but only NL63-active and Omicron are present."),
    "P5_LLC_D1_S20_t0": dict(
        label="LLC-MK2, day 1, 20.0 ms, t0",
        filters={"cell_line": "LLC", "replicate": "D1", "setting": "S20",
                 "acq_window": "t0"},
        matched=True, primary=False,
        note="Clean within-cell-line population: one session, one setting, "
             "one window, three conditions (Wuhan, NL63-active, "
             "NL63-inactive) with 3/2/2 wells. Omicron was not used on "
             "LLC-MK2."),
    "P5b_LLC_D1_S20": dict(
        label="LLC-MK2, day 1, 20.0 ms, all windows",
        filters={"cell_line": "LLC", "replicate": "D1", "setting": "S20"},
        matched=False, primary=False,
        note="Window composition differs between conditions (Wuhan also "
             "contributes a 60 min window), so window and condition are "
             "partially confounded."),
    "P6_crosscell_S20_NL63act": dict(
        label="Calu-3 vs LLC-MK2 at 20.0 ms, NL63-active (CONFOUNDED)",
        filters={"setting": "S20", "condition": "NL63 | NL63 | active"},
        matched=False, primary=False, group_by="cell_line",
        note="CELL LINE IS CONFOUNDED WITH SESSION: all LLC-MK2 data are from "
             "day 1 and all Calu-3 S20 data are from day 2. NL63-active is "
             "the only condition shared at a common acquisition setting."),
}
PRIMARY = "P1_Calu3_D1_S24"

#: populations whose grouping variable is not `condition`
GROUP_VAR_DEFAULT = "condition"

# ------------------------------------------------------------------- support
SUPPORT = dict(
    # a cluster must be observed this often in the population to be described
    min_traj_cluster=20,
    min_movies_cluster=3,
    min_wells_cluster=2,
    max_single_movie_share=0.60,
    max_single_well_share=0.80,
    # a condition must be sampled this well to enter a contrast
    min_group_movies=3,
    min_group_wells=1,
    min_group_traj=50,
    # for a rare / apparently exclusive phenotype: how many observations are
    # required in the enriched condition, and how well the depleted conditions
    # must be sampled for an observed zero to carry any weight
    min_traj_in_enriched=15,
    min_denominator_in_depleted=200,
)

#: a cluster at or below this share of the population is "rare"
RARE_MAX_PREVALENCE = 0.05
#: a cluster at or above this share is "common"
COMMON_MIN_PREVALENCE = 0.02
#: a cluster present at this prevalence in EVERY condition is "universal"
UNIVERSAL_MIN_PER_CONDITION = 0.02
#: relative spread below which a universal phenotype counts as non-preferential
UNIVERSAL_MAX_RELATIVE_RANGE = 0.50

#: Haldane-Anscombe correction, used only for the log ratio; the unsmoothed
#: counts and proportions are always retained alongside
HALDANE = 0.5

# ----------------------------------------------------------------- selection
#: no more than this many shortlisted clusters may come from one
#: (representation, algorithm) pair or be driven by one condition, per strategy
DIVERSITY_CAP_PER_STRATEGY = dict(representation=12, algorithm=25,
                                  top_condition=18, model_id=4)
#: Pareto fronts retained per strategy
MAX_FRONTS = 4
#: hard cap on shortlist size per strategy per analysis
MAX_PER_STRATEGY = 90

# ------------------------------------------------------------------ families
#: Jaccard thresholds explored for the sensitivity analysis; the middle value
#: is the default used for the catalogue
JACCARD_GRID = [0.40, 0.50, 0.60, 0.70]
JACCARD_DEFAULT = 0.50
#: a candidate may also join a family through containment (one phenotype
#: appearing as several subclusters in a finer model)
CONTAINMENT_THRESHOLD = 0.75
#: motion-profile agreement required in addition to membership overlap, so
#: that physically distinct clusters are never merged on prevalence alone
MIN_PROFILE_CORRELATION = 0.60
TARGET_FAMILIES = (10, 30)

# ------------------------------------------------------------------- profiles
PHYSICAL = ["D_effective_100ms", "alpha_nonnegative", "radius_gyration_um",
            "asymmetry_wagner", "displacement_autocorr_normalized",
            "trajectory_complexity_index",
            "global_D_dcmss_gap_aware_time_weighted_mean",
            "global_mss_slope_median"]
STATE_OCC = ["time_frac_immobile", "time_frac_confined", "time_frac_free",
             "time_frac_directed", "longest_run_fraction", "occupancy_entropy"]
TEMPORAL = ["switching_rate_per_s", "n_distinct_states", "n_state_runs",
            "n_transitions", "first_state_duration_s", "last_state_duration_s",
            "rate_toward_immobile_per_s", "rate_away_immobile_per_s",
            "rate_immediate_reversals_per_s", "half_mobility_change_normalized"]
TECHNICAL = ["duration_s", "n_spots", "gap_fraction", "n_gap_events",
             "max_consec_missing", "msd_logfit_r2", "n_valid_pairs",
             "bad_window_fraction"]
PROFILE_COLS = PHYSICAL + STATE_OCC + TEMPORAL

#: Additional saved descriptors profiled for the literature-informed
#: characterisation of each phenotype.  They are NOT used for the
#: membership/motion similarity that forms the families, so adding them does
#: not perturb the family structure; they only inform the naming and the
#: evidence table.
BEHAVIOUR = [
    # per-state diffusion, for rapid/slow free diffusion and tight/loose
    # confinement
    "free_D_gap_aware_time_weighted", "confined_D_gap_aware_time_weighted",
    "immobile_D_gap_aware_time_weighted", "directed_D_gap_aware_time_weighted",
    # run structure, for repeated trapping/release and intermittent motion
    "immobile_n_runs", "confined_n_runs", "free_n_runs", "directed_n_runs",
    "immobile_dwell_median_s", "immobile_dwell_max_s",
    "confined_dwell_median_s", "free_dwell_median_s",
    "directed_dwell_median_s", "directed_dwell_max_s",
    "dwell_median_s", "dwell_sd_s",
    # directionality
    "n_immediate_reversals", "n_toward_immobile", "n_away_immobile",
    "transition_entropy",
    # progression within the trajectory, for progressive confinement /
    # immobilisation and release-like transitions
    "early_half_frac_immobile", "late_half_frac_immobile",
    "early_half_frac_confined", "late_half_frac_confined",
    "early_half_frac_free", "late_half_frac_free",
    "half_change_frac_immobile", "half_change_frac_confined",
    "half_change_frac_free", "half_change_frac_directed",
    "D100_early", "D100_late", "C100",
    "time_to_first_transition_s", "time_to_first_immobile_s",
    "starts_immobile", "state_sequence_len",
]

#: technical-quality thresholds for flagging a phenotype as possibly driven by
#: poor tracking rather than by motion
SHORT_DURATION_S = 1.0
HIGH_GAP_FRACTION = 0.25
LOW_MSD_R2 = 0.50

N_JOBS = 4
SEED = 42


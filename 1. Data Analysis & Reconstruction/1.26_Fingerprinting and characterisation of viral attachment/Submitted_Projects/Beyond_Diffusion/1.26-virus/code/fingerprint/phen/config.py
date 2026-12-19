"""Configuration for cluster-specific phenotype discovery.

Nothing here hardcodes a model id, a population size or an output directory:
the module is driven by a `Dataset` built at run time, so the same code serves
the full-dataset models and the S24 models.
"""
from __future__ import annotations

import os

for _v in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "VECLIB"):
    os.environ.setdefault(f"{_v}_NUM_THREADS", "1")

from pathlib import Path

PROJECT = Path(r"C:\PROJECT_ROOT")
CLEANED = PROJECT / "cleaned_data"
ACQ_TABLE = (CLEANED / "day_effect_investigation_wuhan_v1" / "tables"
             / "t8_movie_acquisition_all.csv")

#: nominal frame interval (exact metadata) -> setting key
SETTING_OF_RATE = {19.9: "S20", 20.0: "S20", 23.8: "S24", 23.9: "S24",
                   33.1: "S33", 49.8: "S50"}
#: INFERRED from the spread of detections; NOT independently verified against
#: camera metadata. Never report these as a measured calibration.
INFERRED_EXTENT_UM = {"S20": 128.920, "S24": 141.696, "S33": 196.468,
                      "S50": 128.920}

NOISE = "noise"
STATES = ["immobile", "confined", "free", "directed"]

# ------------------------------------------------------- support thresholds
#: Deliberately permissive. Every cluster is retained in the numerical tables;
#: these thresholds only populate flag columns and drive the ranked shortlists,
#: so they can be changed during manual exploration without recomputation.
SUPPORT = dict(
    min_traj_cluster=20,        # absolute cluster size anywhere
    min_traj_per_group=10,      # cluster members inside one side of a contrast
    min_movies_cluster=3,       # distinct movies containing the cluster
    min_wells_cluster=2,        # distinct wells containing the cluster
    max_single_movie_share=0.60,   # above this the cluster is one field of view
    max_single_well_share=0.80,
    min_group_movies=3,         # movies on each side of a contrast
    min_group_traj=50,          # trajectories on each side of a contrast
)

#: rare-phenotype definition (prevalence of the cluster in the whole population)
RARE_MAX_PREVALENCE = 0.05
COMMON_MIN_PREVALENCE = 0.02
#: near-zero contrast vectors make a cosine similarity meaningless
MIN_CONTRAST_VECTOR_NORM = 0.01
#: documented smoothing for ratios at zero prevalence; unsmoothed counts and
#: proportions are always retained alongside
HALDANE_PSEUDOCOUNT = 0.5

# ------------------------------------------------------------- groupings
GROUPINGS = ["movie_id", "well_id", "session", "replicate", "cell_line",
             "virus", "variant", "virus_state", "cell_condition", "condition",
             "setting", "acq_window", "inoculum_uL"]
#: written at full movie resolution to parquet, the rest to CSV
HEAVY_GROUPINGS = ["movie_id"]

# ------------------------------------------------------------- contrasts
#: (name, condition_A, condition_B, family)
#: Calu-3 and LLC comparisons are kept separate throughout; a cross-cell-line
#: contrast is labelled as such and carries its own confounding flags.
CALU = "Calu-3 | {v}"
CONTRASTS = [
    # --- within Calu-3
    ("Calu3_Wuhan_vs_Omicron", "Calu-3 | SARS-CoV-2 | Wuhan (ancestral) | na",
     "Calu-3 | SARS-CoV-2 | Omicron BA.1 | na", "virus_within_Calu3"),
    ("Calu3_Wuhan_vs_NL63act", "Calu-3 | SARS-CoV-2 | Wuhan (ancestral) | na",
     "Calu-3 | NL63 | NL63 | active", "virus_within_Calu3"),
    ("Calu3_Wuhan_vs_NL63inact", "Calu-3 | SARS-CoV-2 | Wuhan (ancestral) | na",
     "Calu-3 | NL63 | NL63 | inactive", "virus_within_Calu3"),
    ("Calu3_Omicron_vs_NL63act", "Calu-3 | SARS-CoV-2 | Omicron BA.1 | na",
     "Calu-3 | NL63 | NL63 | active", "virus_within_Calu3"),
    ("Calu3_Omicron_vs_NL63inact", "Calu-3 | SARS-CoV-2 | Omicron BA.1 | na",
     "Calu-3 | NL63 | NL63 | inactive", "virus_within_Calu3"),
    ("Calu3_NL63act_vs_NL63inact", "Calu-3 | NL63 | NL63 | active",
     "Calu-3 | NL63 | NL63 | inactive", "activity_within_Calu3"),
    # --- within LLC
    ("LLC_Wuhan_vs_NL63act", "LLC | SARS-CoV-2 | Wuhan (ancestral) | na",
     "LLC | NL63 | NL63 | active", "virus_within_LLC"),
    ("LLC_Wuhan_vs_NL63inact", "LLC | SARS-CoV-2 | Wuhan (ancestral) | na",
     "LLC | NL63 | NL63 | inactive", "virus_within_LLC"),
    ("LLC_NL63act_vs_NL63inact", "LLC | NL63 | NL63 | active",
     "LLC | NL63 | NL63 | inactive", "activity_within_LLC"),
    # --- same virus, different cell line (confounded with session by design)
    ("Wuhan_Calu3_vs_LLC", "Calu-3 | SARS-CoV-2 | Wuhan (ancestral) | na",
     "LLC | SARS-CoV-2 | Wuhan (ancestral) | na", "cell_line"),
    ("NL63act_Calu3_vs_LLC", "Calu-3 | NL63 | NL63 | active",
     "LLC | NL63 | NL63 | active", "cell_line"),
    ("NL63inact_Calu3_vs_LLC", "Calu-3 | NL63 | NL63 | inactive",
     "LLC | NL63 | NL63 | inactive", "cell_line"),
]

#: comparison regimes (B6). `strata` regimes are added at run time, one per
#: acquisition setting the two sides actually share.
REGIMES = ["all", "common_setting", "common_setting_window",
           "D1_common_setting", "D2_common_setting"]

#: the acquisition-sensitivity reference contrast (within-D1 Wuhan, S33 vs S24)
#: Exploratory only: it carries imaging-order and acquisition-window
#: confounding and is not a causal estimate of the setting's effect.
ACQ_SENSITIVITY = dict(
    condition="Calu-3 | SARS-CoV-2 | Wuhan (ancestral) | na",
    day="D1", setting_a="S33", setting_b="S24",
    wells=["Calu3_D1_W1", "Calu3_D1_W2"])

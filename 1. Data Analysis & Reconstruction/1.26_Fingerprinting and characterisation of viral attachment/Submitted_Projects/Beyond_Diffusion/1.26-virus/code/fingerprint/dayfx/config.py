"""Configuration for the targeted Calu-3 D1 vs D2 day-effect investigation.

Scope: Wuhan SARS-CoV-2 on Calu-3, the four wells that share a recorded
inoculum volume of 1 uL. The investigation is diagnostic. It does not modify
any existing result, does not refit any clustering model, does not apply batch
correction and does not exclude anything from the project datasets.

An identical recorded inoculum volume is NOT assumed to imply an identical
viral concentration; the volume is only the reason these four wells are the
least unequal starting point available.
"""
from __future__ import annotations

import os

for _v in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "VECLIB"):
    os.environ.setdefault(f"{_v}_NUM_THREADS", "1")

from pathlib import Path

PROJECT = Path(r"C:\PROJECT_ROOT")
HACK = PROJECT / "SARS2_surface_dynamics_hackathon"
CLEANED = PROJECT / "cleaned_data"
SPOTS_CLEAN = CLEANED / "spots"
FULL_OUT = CLEANED / "feature_clustering_full_primary_v1"

OUT = CLEANED / "day_effect_investigation_wuhan_v1"
SUBDIRS = ["tables", "figures", "figures/acquisition", "figures/tracking",
           "figures/detection", "figures/spatial", "figures/motion",
           "figures/matched", "reports", "logs", "_cache"]

# ------------------------------------------------------------------ population
WELLS = ["Calu3_D1_W1", "Calu3_D1_W2", "Calu3_D2_W1", "Calu3_D2_W2"]
WELL_FOLDER = {
    "Calu3_D1_W1": "Calu3_D1_W1_Wuhan",
    "Calu3_D1_W2": "Calu3_D1_W2_Wuhan",
    "Calu3_D2_W1": "Calu3_D2_W1_Wuhan",
    "Calu3_D2_W2": "Calu3_D2_W2_Wuhan",
}
DAY_OF = {"Calu3_D1_W1": "D1", "Calu3_D1_W2": "D1",
          "Calu3_D2_W1": "D2", "Calu3_D2_W2": "D2"}
# W2 is the primary comparison: 10 t0 movies on both days
PRIMARY_PAIR = ("Calu3_D1_W2", "Calu3_D2_W2")
SECONDARY_PAIR = ("Calu3_D1_W1", "Calu3_D2_W1")

DAY_COLORS = {"D1": "#2f6fb3", "D2": "#c8651a"}
WELL_COLORS = {"Calu3_D1_W1": "#6fa8dc", "Calu3_D1_W2": "#2f6fb3",
               "Calu3_D2_W1": "#e8a06a", "Calu3_D2_W2": "#c8651a"}

STATES = ["immobile", "confined", "free", "directed"]
STATE_COL = "class_final"
SEED = 42

# frame intervals present in this population, rounded for grouping (ms)
FI_TOL_MS = 0.5          # two movies share an interval if within this
COMMON_FI_MS = 23.9      # the interval available on both days

# existing fitted partitions to be *read* (never refitted)
INSPECT_MODELS = ["F2__kmeans__k4", "F3__gmm__k3"]

# intensity grouping (defined independently of clustering and repeatability)
INTENSITY_FEATURE = "median_intensity_ch1"   # per-spot, aggregated per movie
N_TASKS = 8


def ensure_out() -> None:
    for d in SUBDIRS:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)


def P(*parts) -> Path:
    p = OUT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

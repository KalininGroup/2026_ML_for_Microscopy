"""Configuration for the full-dataset primary-fingerprint analysis.

Output goes to a NEW versioned directory.  Nothing under ``cleaned_data`` that
was produced by the cleaning, screening, reliability or pilot-clustering stages
is modified.
"""
from __future__ import annotations

import os

# Must be set before numpy/sklearn import anywhere in a worker process.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
from pathlib import Path

_HERE = Path(__file__).resolve()
PROJECT = Path(os.environ.get("VFP_PROJECT", _HERE.parents[2]))
CLEANED = PROJECT / "cleaned_data"
SPOTS = CLEANED / "spots"
DATASETS = CLEANED / "datasets" / "all"

#: pilot outputs, read-only here
SCREEN_DIR = CLEANED / "feature_screen_all_5000_42"
RELY_DIR = CLEANED / "feature_corrections_reliability_v1"
PILOT_OUT = CLEANED / "feature_clustering_v1"

#: this stage.  Overridable so that the identical pipeline can be run on a
#: restricted training population (for example the homogeneous-acquisition S24
#: Calu-3 population) without forking any code.  The default is unchanged, so
#: an unmodified invocation reproduces the original full-dataset analysis.
OUT = CLEANED / os.environ.get("VFP_OUT", "feature_clustering_full_primary_v1")

STATES = ["immobile", "confined", "free", "directed"]
STATE_ABBR = {"immobile": "I", "confined": "C", "free": "F", "directed": "D"}
STATE_COL = "class_final"
SEED = 42

# ----------------------------------------------------- extraction constants
# Identical to the verified screening implementation.
MIN_PAIRS = 8
MIN_MOMENT_PAIRS = 20
MAX_MSD_LAG_S = 0.20
MIN_FIT_LAGS = 3
REFERENCE_LAGS_S = [0.05, 0.10, 0.20]
LAG_REL_TOL = 0.15
EARLY_WINDOW_S = 0.5

# ------------------------------------------------------- analysis constants
COMBINATIONS = ["F1", "F2", "F3", "F1+F2", "F1+F3", "F2+F3", "F1+F2+F3"]
K_RANGE = list(range(2, 11))
VARIANCE_TARGET = 0.90
#: HDBSCAN min_cluster_size as a fraction of the eligible population
HDBSCAN_MCS_FRACTIONS = [0.001, 0.005, 0.010]
HDBSCAN_MIN_SAMPLES = [10, 25]
#: sampled-silhouette screening
SIL_SAMPLE_N = 5000
#: stratified per-cluster silhouette for selected models
SIL_PER_CLUSTER_MAX = 500
N_JOBS = 4

SUBDIRS = [
    "features", "preprocessing", "pca", "clustering", "clustering/labels",
    "clustering/models", "biological", "biological/prevalence",
    "multistate", "multistate/labels", "multistate/prevalence",
    "interpretation", "baseline",
    "figures", "figures/pca", "figures/clustering", "figures/biological",
    "figures/repeatability", "figures/interpretation", "reports", "logs",
    "_checkpoints",
]


def ensure_out() -> Path:
    for s in SUBDIRS:
        (OUT / s).mkdir(parents=True, exist_ok=True)
    return OUT


def P(*parts) -> Path:
    p = OUT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def versions() -> dict:
    import numpy, pandas, scipy, sklearn
    v = {"python": __import__("sys").version.split()[0],
         "numpy": numpy.__version__, "pandas": pandas.__version__,
         "scipy": scipy.__version__, "sklearn": sklearn.__version__}
    try:
        import hdbscan
        v["hdbscan"] = hdbscan.__version__
    except Exception:
        v["hdbscan"] = "unavailable"
    try:
        import pyarrow
        v["pyarrow"] = pyarrow.__version__
    except Exception:
        pass
    return v


def write_versions() -> None:
    (OUT / "logs" / "environment.json").write_text(
        json.dumps(versions(), indent=2), encoding="utf-8")

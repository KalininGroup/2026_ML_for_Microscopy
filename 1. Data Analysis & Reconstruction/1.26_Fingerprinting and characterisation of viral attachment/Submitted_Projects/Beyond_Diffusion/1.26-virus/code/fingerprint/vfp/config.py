"""Paths, constants and reproducibility settings for the fingerprint analysis.

Paths are resolved relative to a single PROJECT root so that the code can be
relocated without editing machine-specific absolute paths throughout.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------- roots
# Resolve the project root from this file's location: <PROJECT>/fingerprint/vfp/
_HERE = Path(__file__).resolve()
PROJECT = Path(os.environ.get("VFP_PROJECT", _HERE.parents[2]))

CLEANED = PROJECT / "cleaned_data"
SCREEN_DIR = CLEANED / "feature_screen_all_5000_42"
RELY_DIR = CLEANED / "feature_corrections_reliability_v1"
DOWN_DIR = CLEANED / "feature_temporal_downsampling_v1"
NOTEBOOK_CODE = PROJECT / "fingerprint" / "notebook_code"

OUT = CLEANED / "feature_clustering_v1"

# --------------------------------------------------------------- constants
STATES = ["immobile", "confined", "free", "directed"]
BLOCKS = ["F1", "F2", "F3"]
SEED = 42

# Extraction thresholds used by the upstream notebooks (for documentation and
# for any re-derivation; they are NOT re-applied here).
MIN_PAIRS = 8
MIN_MOMENT_PAIRS = 20
MAX_MSD_LAG_S = 0.20
MIN_FIT_LAGS = 3
REFERENCE_LAGS_S = [0.05, 0.10, 0.20]
LAG_REL_TOL = 0.15
EARLY_WINDOW_S = 0.5
STATE_COL = "class_final"

# Screening-stage correlation screening settings
MIN_CORR_PAIRS = 100
HIGH_CORR = 0.90

# Reference counts reported in the brief, verified in stage 1.
REFERENCE_CLAIMS = {
    "dataset_A_tracks": 77184,
    "dataset_B_landing": 69822,
    "dataset_A_non_landing": 7362,
    "dataset_A_all_segments": 163849,
    "n_wells": 23,
    "screen_sample": 5000,
    "candidates_F1": 63,
    "candidates_F2": 121,
    "candidates_F3": 90,
    "candidates_total": 274,
    "additions_total": 65,
    "catalogue_total": 339,
    "single_state_pct": 81.84,
    "multi_state_n": 908,
    "segments_screened": 10485,
    "compressed_reproduction_pct": 98.8,
    "gap_references": 172,
    "gap_trials": 13760,
    "length_refs_100": 46,
    "length_refs_200": 45,
    "length_trials": 4540,
    "downsampling_refs": 263,
    "downsampling_tracks": 248,
    "downsampling_pairs": 2367,
    "D_duration_spearman": -0.549,
    "high_corr_pairs": 960,
    "negative_alpha": 270,
}


@dataclass
class RunConfig:
    """Configuration of one analysis run."""
    out_dir: Path = OUT
    seed: int = SEED
    # Clustering grid
    k_range: tuple = tuple(range(2, 11))
    hdbscan_min_cluster_sizes: tuple = (25, 50, 100, 150, 250)
    hdbscan_min_samples: tuple = (5, 25)
    # PCA variance targets
    variance_targets: tuple = (0.80, 0.90, 0.95)
    fixed_n_components: tuple = (2, 3)
    # Stability
    stability_n_repeats: int = 20
    stability_subsample: float = 0.80
    n_jobs: int = max(1, (os.cpu_count() or 4) - 2)

    def path(self, *parts) -> Path:
        p = self.out_dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def ensure_out(cfg: RunConfig | None = None) -> Path:
    cfg = cfg or RunConfig()
    for sub in ["review", "manifests", "preprocessing", "pca", "clustering",
                "stability", "comparison", "interpretation", "models",
                "figures", "reports", "logs"]:
        (cfg.out_dir / sub).mkdir(parents=True, exist_ok=True)
    return cfg.out_dir


def versions() -> dict:
    import importlib.metadata as md
    import sys
    out = {"python": sys.version.split()[0]}
    for m in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib",
              "hdbscan", "pyarrow"]:
        try:
            out[m] = md.version(m)
        except Exception:
            out[m] = "not installed"
    return out

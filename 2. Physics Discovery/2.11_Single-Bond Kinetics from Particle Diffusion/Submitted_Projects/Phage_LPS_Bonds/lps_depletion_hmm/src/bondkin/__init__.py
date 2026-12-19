"""bondkin: bond counts and single-bond kinetics from phage trajectories.

Microscopy Hackathon 3, challenge 2.11 ("Single-Bond Kinetics from Particle Diffusion").
See docs/00-problem-statement.md for the task and docs/03-background.md for the model.

Units, everywhere in this package:
    positions  µm      (x_um, y_um)
    time       s       (t_s, dt_s)
    D          µm²/s   (D_anchor)
    rates      1/s     (kon per free site at c = 1, koff and kdig per bond)
"""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]

# Extracted dataset (see scripts/download_data.sh). Override with BONDKIN_DATA.
DATA_ROOT = Path(
    os.environ.get(
        "BONDKIN_DATA",
        REPO_ROOT / "data" / "raw" / "Phage_tracking_kinetics_hackaton" / "public",
    )
)

# Derived, regenerable outputs (fits, posteriors, prediction store); never under DATA_ROOT.
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

# The four dataset subsets. Only data/ and test/ are scored; the examples carry truth.
SETS = ("data", "test", "examples_bonds", "examples_kinetics")
SCORED_SETS = ("data", "test")

# Columns of every tracks/<movie_id>.parquet; `bonds` exists only in examples_bonds.
TRACK_COLUMNS = ("movie_id", "track_id", "frame", "t_s", "x_um", "y_um")
BOND_COLUMN = "bonds"

# Per-movie answers, in the order of the submission templates.
PARAMS = ("kon", "koff", "kdig", "D_anchor")
PARAM_UNITS = {"kon": "1/s", "koff": "1/s", "kdig": "1/s", "D_anchor": "um^2/s"}

# Floors used by the organisers' score.py (mean absolute log10 error).
SCORE_EPS = {"kon": 1e-4, "koff": 1e-4, "kdig": 1e-4, "D_anchor": 1e-3}

from .io import load_conditions, load_kinetics_truth, load_movies, load_tracks, tracks_path  # noqa: E402

__all__ = [
    "BOND_COLUMN",
    "DATA_ROOT",
    "PARAMS",
    "PARAM_UNITS",
    "REPO_ROOT",
    "PROCESSED_DIR",
    "SCORED_SETS",
    "SCORE_EPS",
    "SETS",
    "TRACK_COLUMNS",
    "load_conditions",
    "load_kinetics_truth",
    "load_movies",
    "load_tracks",
    "tracks_path",
]

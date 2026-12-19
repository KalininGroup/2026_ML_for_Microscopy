"""Settings and paths shared by the whole program."""
from pathlib import Path

# Project folders (this file is src/unlabeled/config.py)
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # put the three challenge datasets here
TRAINING_DIR = DATA_DIR / "training"  # training_CryoET.csv, training_WL.csv
MODEL_DIR = ROOT / "models"           # saved lamella model (proofread_model.joblib)
RESULTS_DIR = ROOT / "results"        # default output folder
CACHE_DIR = DATA_DIR / "cache"        # reusable measurements (safe to delete)

SEED = 0

MIN_VOXELS = 100  # candidates smaller than this count as empty

# Placement check: warn when a candidate has less than this share of the median
# contrast of its volume. Shifting labels by 2 voxels left at most 0.36, while
# the real candidates of the volumes with ground truth kept at least 0.72.
MIN_CONTRAST = 0.55

# Per 3D dataset:
#   step    use every n-th voxel (2 for the placenta: 8 times less data, and the
#           true ranking of the 20 candidates with ground truth is unchanged)
#   leaf    smallest leaf of the trees
#   target  what the trees predict: the Dice itself, or the rank by Dice within
#           each volume (better when volumes differ a lot, as in the placenta)
#   forests number of forests averaged for one score
#   cues    cues compared between the candidates of a volume
#   context cues describing the volume as a whole (median over its candidates)
DATASETS = {
    "CryoET": dict(name="synaptic vesicles", step=1, leaf=4, target="dice",
                   forests=3, context=[],
                   cues=["closed", "closed_n", "blob5", "blob7", "log_tiny",
                         "added3", "small_arcs", "surface", "flat", "volume"]),
    "WL": dict(name="placenta", step=2, leaf=3, target="rank",
               forests=1, context=["log_fill"],
               cues=["blob5", "blob7", "blob9", "added3", "removed3", "removed5",
                     "log_surface", "flat", "gaps3", "gaps5", "log_volume"]),
}


BLOCK = 112  # edge of the simulated blocks, in subsampled voxels
MIXED_COPIES = 4  # placenta: extra copies per simulated volume with 2-3 damage kinds combined


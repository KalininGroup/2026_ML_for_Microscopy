"""All fixed settings, identical to the run that produced the reported results.

Do not tune these on test results. Any change must be justified on training
specimens only (inner records), and the report must say so.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# ---------------- views and modalities ----------------
BSE_VIEWS = ("bse_low", "bse_high")
SE_VIEWS = ("se_low", "se_high")
MODALITIES = {"BSE": BSE_VIEWS, "SE": SE_VIEWS}
# file name prefix of saved models: {prefix}_{held_out}_seed{k}.pt
MODEL_PREFIX = {"BSE": "unetgn_test", "SE": "unetgn_SE_test"}

# ---------------- model ----------------
BASE_CHANNELS = 16
GN_GROUPS = 8

# ---------------- training ----------------
PATCH = 256              # random crop size
BATCH = 16
LR = 1e-3                # peak learning rate of the OneCycle schedule
WEIGHT_DECAY = 1e-4
PCT_START = 0.1          # OneCycle warm-up share
EPOCHS = 60
STEPS_PER_EPOCH = 8      # 60 x 8 = 480 steps
AVG_FROM = 0.75          # average weights over the last 25% of steps (once per epoch)

# ---------------- augmentation ----------------
CONTRAST = (0.7, 1.3)
BRIGHTNESS = 0.15        # uniform(-0.15, +0.15)
NOISE_MAX = 0.08         # Gaussian noise sigma ~ uniform(0, 0.08)

# ---------------- ensembles ----------------
N_MEMBERS = 5            # final test ensembles (seeds 0..4)
N_INNER = 3              # inner checks on training specimens only (seeds 0..2)
PROB_THRESHOLD = 0.5     # pixel is carbide if ensemble-mean probability > 0.5
AMBIGUOUS = (0.2, 0.8)   # "ambiguous" pixel band, used only as a diagnostic feature

# ---------------- decision policy ----------------
FIRST_VIEW = "bse_low"
SECOND_VIEW = "se_low"
TOL = 5.0                # official tolerance in percentage points
T_HEADLINE = 5           # accept if |BSE - SE| <= 5 pp; fixed in advance
T_LIST = (3, 5, 8, 10, 15, None)   # None = accept all
N_SEEDS = 20             # random-upgrade control seeds
UPGRADE_FRACTION = 0.5   # default share of regions given bse_high (the original control)
UPGRADE_FRACTIONS = (0.25, 0.5, 0.75, 1.0)   # declared budgets for the random-upgrade control
EXAMPLE_MARGIN = 2.0     # pp: "se_low helped" if the answer beats bse_low alone by at least this

# ---------------- locations ----------------
COLAB_DRIVE_DIR = "/content/drive/MyDrive/michack_models_v2"


def work_dir():
    """Folder holding models, records and policy outputs.

    Order: env var STOP_POLICY_DIR, then the Colab Drive folder if mounted,
    then results/stop_policy inside the repository (git-ignored).
    """
    env = os.environ.get("STOP_POLICY_DIR")
    if env:
        path = Path(env)
    elif Path(COLAB_DRIVE_DIR).is_dir():
        path = Path(COLAB_DRIVE_DIR)
    else:
        path = ROOT / "results" / "stop_policy"
    path.mkdir(parents=True, exist_ok=True)
    return path


def data_dir():
    return ROOT / "data" / "processed"


def get_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

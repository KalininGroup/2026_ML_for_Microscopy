"""Central configuration.

Everything that can change a result lives here or in the tuned-parameter file written by the
development stage; both enter the freeze fingerprint (see `freeze.py`).
"""

import hashlib
import json
import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("TRUST118_WORK", Path.cwd()))
STARTER = Path(os.environ.get("TRUST118_STARTER", WORK / "starter"))
DATA = Path(os.environ.get("TRUST118_DATA", WORK / "data"))
# Smoke mode: keep only the first N base scenes (or images) of every subsplit, with its own
# cache and results folders so that a reduced run never mixes with the full run.
MAX_SCENES = int(os.environ["TRUST118_MAX_SCENES"]) if os.environ.get("TRUST118_MAX_SCENES") else None
_TAG = f"smoke-{MAX_SCENES}" if MAX_SCENES else ""
CACHE = Path(os.environ.get("TRUST118_CACHE", WORK / "cache118")) / _TAG
OUT = Path(os.environ.get("TRUST118_OUT", WORK / "results")) / _TAG
MODELS = CACHE / "models"

# The starter package provides the official matching, metrics and evaluator.
if str(STARTER / "src") not in sys.path:
    sys.path.insert(0, str(STARTER / "src"))

# ---- protocol constants (fixed by the challenge) ----
TOLERANCE = 2.0  # matching radius, pixels
FAIL_F1 = 0.8  # an image is a reliability failure when F1 < 0.8
OFFICIAL_COVERAGES = (0.25, 0.5, 0.75, 1.0)
SEED = 118

# ---- development sub-splits ----
# The official "validation" split is our development data. It is divided by base scene into
# two disjoint halves: "dev-train" trains the networks, "dev-calib" tunes detectors, selects
# the main method and fits/calibrates every confidence model. This prevents networks from
# being calibrated on the very scenes they memorised.
DEV_TRAIN_FRACTION = 0.3

# ---- enhancers (same fixed detector afterwards) ----
ENHANCERS = {
    "raw": {},
    "gauss": {"sigma": 1.0},  # the starter's Gaussian baseline
    "median": {"size": 3},
    "tv": {"weight": 0.08},
    "wavelet": {},
    "nlm": {"h_factor": 0.8},
    "bm3d": {"stage": "hard"},
    "unet_n2v": {},
    "unet_sbd": {},
}
LEARNED_ENHANCERS = ("unet_n2v", "unet_sbd")

# ---- detectors ----
DETECTORS = {
    # starter detector, unchanged
    "v1": {"min_distance": 4, "threshold": 0.25},
    # spacing-adaptive detector; thresholds below are defaults, tuned on dev-calib raw images
    "v2": {"win_factor": 0.8, "rad_factor": 0.25, "nms_factor": 0.55, "min_nms": 2.5,
           "prom_threshold": 0.10, "bg_threshold": 0.45},
}
FIXED_DETECTORS = ("v1", "v2")
# Learned detectors form a separate comparison track (protocol rule).
LEARNED_DETECTORS = ("heat", "plseg")

# ---- perturbations used for stability features ----
PERTURBATIONS = ("flip", "renoise")
RENOISE_FACTOR = 0.5  # added noise = 0.5 x estimated noise

# ---- networks ----
NET = {"width": 16, "steps": int(os.environ.get("TRUST118_NET_STEPS", 1500)), "batch": 16,
       "lr": 2e-3, "n_ensemble": 3, "heat_sigma": 1.5, "heat_threshold": 0.5, "patch": 128}
GPU_BATCH = 32  # images per forward pass for learned enhancers and detectors


def device():
    """CUDA when available (Kaggle), else CPU. Imported lazily so workers stay torch-free."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def process_pool(workers):
    """Process pool whose workers each use one BLAS/OpenMP thread (no oversubscription).

    Spawned children read these variables when their libraries load. The parent has already
    loaded its own libraries, so its thread settings are unaffected.
    """
    from concurrent.futures import ProcessPoolExecutor
    os.environ.update({k: "1" for k in _THREAD_VARS})
    return ProcessPoolExecutor(workers)


PLSEG ={"threshold": 0.1, "weights": DATA / "external" / "weights_localization_model.pth",
         "md5": "d4c4b7e94989f3a61b5bcba190b5e25e"}

# ---- confidence ----
MIN_FAILURE_EVENTS = 20  # below this, a direct classifier of F1 < 0.8 is not trusted
DOMAIN_QUANTILE = 0.99  # one-sided domain-guard quantile on development raw descriptors
DOMAIN_CAP = 0.5  # confidence ceiling for images harder than anything seen in development
RISK_TARGET = 0.05  # acceptance rule: accepted-image failure rate <= 5 % ...
# Pre-registered risk targets, tested in this order (Bonferroni across targets). With about 67
# calibration scenes a distribution-free scene-level guarantee needs n >= log(1/delta) / alpha
# scenes at the very least, so 5 % is at the edge of what is certifiable and 10 % is the fallback.
RISK_TARGETS = (0.05, 0.10)
RISK_DELTA = 0.05  # ... with probability >= 95 %
COLUMN_COVERAGE = 0.9  # conformal position-error bound level
MISSING_LR = 2.0  # likelihood-ratio threshold for missed-column candidates (tuned on dev-calib)


def fingerprint(obj) -> str:
    """Short, stable hash of any JSON-serialisable object."""
    blob = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def static_config() -> dict:
    """Every static choice that can change a result."""
    return {"tol": TOLERANCE, "fail": FAIL_F1, "enh": ENHANCERS, "det": DETECTORS,
            "pert": PERTURBATIONS, "renoise": RENOISE_FACTOR, "net": NET,
            "plseg": {k: str(v) for k, v in PLSEG.items()}, "seed": SEED,
            "dev_train_fraction": DEV_TRAIN_FRACTION, "min_fail": MIN_FAILURE_EVENTS,
            "domain": [DOMAIN_QUANTILE, DOMAIN_CAP], "risk": [RISK_TARGETS, RISK_DELTA],
            "col_cov": COLUMN_COVERAGE}

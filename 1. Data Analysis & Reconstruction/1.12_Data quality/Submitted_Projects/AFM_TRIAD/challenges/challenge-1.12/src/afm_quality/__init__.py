"""AFM image-quality assessment for Challenge 1.12 ("Data Quality").

Project: Distinguishing Genuine Surface Features from Noise and Artifacts in
Atomic Force Microscopy (Microscopy Hackathon 3, team MTC).

Public API
----------
``assess_image(image_or_path, config=None)`` -> dict
    Score one NHF file, ``ImageData`` object or ``(forward_nm, backward_nm)``
    pair.  Returns ``score`` (0-100), ``subscores`` (detail, noise, line,
    consistency), ``features``, ``baselines``, ``warnings`` and provenance.
``assess_pair(forward_nm, backward_nm, ...)`` -> dict
    Same for in-memory arrays in nanometres.
``corrupt_image`` / ``corrupt_pair``
    Controlled corruptions of real pairs (noise, row offsets, row gain, spikes,
    blur, shared stripe).
``evaluate`` / ``evaluate_corruptions``
    Cohort and corruption evaluation helpers (imported lazily from
    ``afm_quality.evaluation``).
"""
from __future__ import annotations

from .config import (
    CONFIG_DIR,
    DEFAULT_SCORING,
    PROJECT_ROOT,
    list_nhf_files,
    load_calibration,
    load_corruption_config,
    load_scoring_config,
    resolve_data_dir,
)
from .corruptions import CORRUPTION_KINDS, corrupt_pair, corruption_seed
from .engine import assess_image, assess_pair, explain_score, load_nhf_pair
from .features import compute_features, prepare_pair
from .scoring import calibrate_from_features, combine_subscores, subscores_from_features

__version__ = "1.0.0"


def corrupt_image(forward_nm, backward_nm, kind: str, level: float, rq_ref: float,
                  seed: int | None = None, **fixed):
    """Convenience alias of :func:`afm_quality.corruptions.corrupt_pair`."""
    return corrupt_pair(forward_nm, backward_nm, kind, level, rq_ref, seed=seed, **fixed)


def evaluate(*args, **kwargs):
    """Lazy proxy to :func:`afm_quality.evaluation.evaluate_corruptions`."""
    from .evaluation import evaluate_corruptions
    return evaluate_corruptions(*args, **kwargs)


__all__ = [
    "assess_image", "assess_pair", "explain_score", "load_nhf_pair",
    "corrupt_image", "corrupt_pair", "corruption_seed", "CORRUPTION_KINDS",
    "evaluate", "compute_features", "prepare_pair",
    "calibrate_from_features", "subscores_from_features", "combine_subscores",
    "load_scoring_config", "load_calibration", "load_corruption_config",
    "resolve_data_dir", "list_nhf_files", "DEFAULT_SCORING", "CONFIG_DIR", "PROJECT_ROOT",
]

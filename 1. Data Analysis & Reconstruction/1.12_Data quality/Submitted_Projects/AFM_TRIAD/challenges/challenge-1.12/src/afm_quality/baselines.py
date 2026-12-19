"""Baseline quality metrics evaluated on the same features.

All baselines are derived from the engine's feature dictionary so that every
metric is computed on the identical plane-detrended arrays and trimmed region:

* ``Rq_smoothness``     – negative RMS roughness (-Rq_T).  Higher = smoother,
  i.e. the conventional "smoothness is quality" assumption.
* ``SNR_Rq``            – roughness-to-noise ratio Rq_T / noise_sigma.
* ``Laplacian_variance``– variance of the discrete Laplacian of T (sharpness).
* ``Brenner_gradient``  – mean squared horizontal second-neighbour difference
  of T (Brenner autofocus-type gradient).
"""
from __future__ import annotations

from typing import Any

BASELINES: dict[str, dict[str, Any]] = {
    "Rq_smoothness": {
        "column": "Rq_T_nm",
        "sign": -1.0,
        "units": "nm",
        "label": "Roughness Rq (lower = smoother)",
        "short": "Rq (smoothness)",
    },
    "SNR_Rq": {
        "column": "snr_Rq",
        "sign": +1.0,
        "units": "1",
        "label": "Roughness / noise SNR",
        "short": "SNR (Rq/sigma)",
    },
    "Laplacian_variance": {
        "column": "lapvar_T_nm2",
        "sign": +1.0,
        "units": "nm^2/px^4",
        "label": "Laplacian variance (sharpness)",
        "short": "Laplacian var.",
    },
    "Brenner_gradient": {
        "column": "brenner_T_nm2",
        "sign": +1.0,
        "units": "nm^2",
        "label": "Brenner gradient",
        "short": "Brenner",
    },
    "Proposed_Q": {
        "column": "score",
        "sign": +1.0,
        "units": "0-100",
        "label": "Proposed quality score Q",
        "short": "Proposed Q",
    },
}

# Order used in figures/tables (proposed last or first as needed).
METRIC_ORDER = ["Proposed_Q", "Rq_smoothness", "SNR_Rq", "Laplacian_variance", "Brenner_gradient"]


def oriented_metric(name: str, features: dict[str, Any], score: float) -> float:
    """Return a baseline metric oriented so that higher = presumed better."""
    spec = BASELINES[name]
    if name == "Proposed_Q":
        return float(score)
    return float(spec["sign"]) * float(features[spec["column"]])


def baseline_table(features: dict[str, Any], score: float) -> dict[str, float]:
    """Raw and orientation-corrected values of every metric for one assessment.

    Keys are ``raw_<name>`` and ``oriented_<name>``; ``oriented_`` metrics are
    always "higher = presumed better" so they can be correlated with severity.
    """
    out: dict[str, float] = {}
    for name, spec in BASELINES.items():
        if name == "Proposed_Q":
            raw = float(score)
        else:
            raw = float(features[spec["column"]])
        out["raw_" + name] = raw
        out["oriented_" + name] = float(spec["sign"]) * raw
    return out


ORIENTED_COLUMNS = ["oriented_" + name for name in METRIC_ORDER]

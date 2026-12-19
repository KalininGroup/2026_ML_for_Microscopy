"""Named replay reconstructors and scan policies."""
from __future__ import annotations

import json
from pathlib import Path

from . import replay as RP

FRACTIONS = [0.1, 0.125, 0.2, 0.25, 0.375, 0.5, 0.75]
POLICY_JSON = Path(__file__).resolve().parent / "policy.json"                 # adaptive: highest mean quality
POLICY_HEDGED_JSON = Path(__file__).resolve().parent / "policy_hedged.json"   # adaptive_hedged: smaller loss on scene changes

def _structured():
    from . import recon as R
    return RP.Spatial(R.structured, "structured")


def _unet():
    from . import methods
    return RP.Spatial(methods.raw_unet, "unet")


RECONS = {"linear": RP.Linear, "prev": RP.Prev, "fusion": RP.Fusion, "structured": _structured, "unet": _unet}
FIXED = ("uniform", "uniform_ends", "interleaved", "random")
# uncertainty calibration is fitted per schedule class on the calibration sequence (scripts/fit_calibration.py)
SCHEDULE_CLASSES = {"fixed": ("interleaved", "uniform"), "adaptive": ("adaptive", "adaptive_hedged")}


def schedule_class(policy_name):
    return "fixed" if policy_name in FIXED else "adaptive"


def replay_calibrator(cals, recon_name, policy_name):
    return cals.get(f"replay:{recon_name}:{schedule_class(policy_name)}")


def adaptive_params(path=None):
    p = Path(path) if path else POLICY_JSON
    return json.loads(p.read_text()) if p.exists() else {}


def policy_factory(name, policy_json=None):
    if name == "uniform":
        return lambda frames: RP.Uniform()
    if name == "uniform_ends":
        return lambda frames: RP.UniformEnds()
    if name == "interleaved":
        return lambda frames: RP.Interleaved()
    if name == "random":
        return lambda frames: RP.RandomRows()
    if name == "adaptive":
        kw = adaptive_params(policy_json)
        return lambda frames: RP.Adaptive(**kw)
    if name == "adaptive_hedged":
        kw = adaptive_params(POLICY_HEDGED_JSON)
        return lambda frames: RP.Adaptive(**kw)
    if name == "oracle":
        return lambda frames: RP.Oracle(frames, 0)
    if name == "oracle_lag1":
        return lambda frames: RP.Oracle(frames, 1)
    raise KeyError(name)

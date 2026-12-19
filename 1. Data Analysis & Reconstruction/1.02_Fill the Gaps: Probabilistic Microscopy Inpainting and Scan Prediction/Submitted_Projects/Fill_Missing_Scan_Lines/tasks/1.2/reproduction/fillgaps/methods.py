"""Named single-frame methods: name -> f(obs, mask) -> (recon, calibrated std)."""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

from . import recon as R, uncertainty as U

ROOT = Path(__file__).resolve().parents[1]
CAL_PATH = ROOT / "models" / "calibration.json"


def raw_linear(obs, mask):
    return R.linear(obs, mask), R.col_bridge_std(obs, mask)


def raw_bridge2d(obs, mask):
    return R.bridge2d(obs, mask)


@functools.lru_cache(maxsize=None)
def _unet(ckpt):
    from . import unet
    return unet.Reconstructor(ckpt)


def raw_unet(obs, mask, ckpt=None):
    from . import unet
    return _unet(str(ckpt or unet.default_ckpt()))(obs, mask)


def raw_structured(obs, mask):
    return R.structured(obs, mask)


RAW = {"linear": raw_linear, "bridge2d": raw_bridge2d, "structured": raw_structured, "unet": raw_unet}


@functools.lru_cache(maxsize=None)
def calibrators(path=None):
    p = Path(path or CAL_PATH)
    return U.load(p) if p.exists() else {}


def get(name, calibrated=True, cal_path=None):
    raw = RAW[name]
    cal = calibrators(cal_path).get(name) if calibrated else None

    def f(obs, mask):
        rec, std = raw(obs, mask)
        std = U.floor_std(std, np.where(mask, 0.0, obs), mask)
        return rec, (cal.apply(std, mask) if cal is not None else np.where(mask, std, 0.0))
    f.__name__ = name
    return f

"""Read-only access to the real SmartScan fields (organizer upload f4c949c). Values in nm for topography (um x 1000)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ..smartscan_io import read_smartscan
from ..segmentation.physical_runner import find_file

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parents[1] / "2026_SKKU_Hackathon" / "organizer_upload_f4c949c"
TOKENS = {"Z": "Z Height", "Error": "Error Signal", "Aux2": "Aux2 In", "Aux3": "Aux3 In", "Aux4": "Aux4 In", "Aux5": "Aux5 In"}
AMP = {"SDM": "Aux4", "PFM": "Aux2"}
PHASE = {"SDM": "Aux5", "PFM": "Aux3"}


def path(material, position, modality, channel, direction) -> Path:
    return find_file(DATA, material, position, modality, TOKENS[channel], direction)


@lru_cache(maxsize=512)
def _load(material, position, modality, channel, direction):
    v = read_smartscan(path(material, position, modality, channel, direction)).values
    if channel == "Z":
        v = v * 1000.0
    v = np.ascontiguousarray(v)
    v.setflags(write=False)        # cached arrays are read-only: source values cannot be modified in memory
    return v


def load(material, position, modality, channel="Z", direction="Forward") -> np.ndarray:
    return _load(material, position, modality, channel, direction).copy()

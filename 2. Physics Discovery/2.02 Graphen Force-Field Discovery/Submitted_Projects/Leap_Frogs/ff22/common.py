"""Shared loading and calibration for challenge 2.2."""
import os
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_CANDIDATES = [os.environ.get("MH3_DATA", ""), _HERE.parent / "data",
               _HERE.parent.parent / "external/2026_ML_for_Microscopy/2. Physics Discovery/2.2 Graphen Force-Field Discovery/data"]
DATA = next((Path(c) for c in _CANDIDATES if c and (Path(c) / "3DStack13-1-coord.npy").exists()), _HERE.parent / "data")
PX = 0.1587  # Å/px, from FFT {10-10} spot of graphene (d = 2.13 Å)


def load():
    S = np.load(DATA / "3DStack13-1-exp.npy")[..., 0]
    C = np.load(DATA / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    frames = [C[k] for k in sorted(C)]
    return S, frames  # frames[i]: (N,3) row, col, class (0 C, 1 Si)

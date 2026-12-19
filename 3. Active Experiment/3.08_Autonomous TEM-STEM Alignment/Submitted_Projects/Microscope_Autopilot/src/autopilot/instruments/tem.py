"""Adapter for the TEM-view digital twin (challenge 2 knobs).

Verified against TEM-view at the kit's pinned commit (54f8bba) on 2026-12-16 (WP02).
`tem.acquire()` returns an Acquisition with `.image` (2-D float array, 224x224) and
`.meta` (calibration, optics); `tem.state()["aberrations"]` reports the current knobs.

Knobs exposed (see docs/BOARDS.md):
    defocus_nm            -> tem.set(defocus_nm=...)
    a1_nm, a1_deg         -> tem.aberrations(A1=(nm, deg))
    b2_nm, b2_deg         -> tem.aberrations(B2=(nm, deg))
    a2_nm, a2_deg         -> tem.aberrations(A2=(nm, deg))
    a3_nm, a3_deg         -> tem.aberrations(A3=(um, deg))
    cs_um                 -> tem.aberrations(Cs_um=...)
"""

from __future__ import annotations

from typing import Any

import numpy as np

_AB_PAIRS = (
    ("A1", "a1_nm", "a1_deg"),
    ("B2", "b2_nm", "b2_deg"),
    ("A2", "a2_nm", "a2_deg"),
    ("A3", "a3_nm", "a3_deg"),
)


def _image(acq: Any) -> np.ndarray:
    """Pull the 2-D image out of an acquisition (Acquisition.image, dict, or ndarray)."""
    if isinstance(acq, np.ndarray):
        return acq.astype(float)
    if isinstance(acq, dict):
        if isinstance(acq.get("image"), np.ndarray):
            return acq["image"].astype(float)
        for value in acq.values():
            if isinstance(value, np.ndarray) and value.ndim == 2:
                return value.astype(float)
    else:
        img = getattr(acq, "image", None)
        if isinstance(img, np.ndarray) and img.ndim == 2:
            return img.astype(float)
        arrays = getattr(acq, "arrays", None)
        if isinstance(arrays, dict) and isinstance(arrays.get("image"), np.ndarray):
            return arrays["image"].astype(float)
        for name in dir(acq):
            if name.startswith("_"):
                continue
            value = getattr(acq, name, None)
            if isinstance(value, np.ndarray) and value.ndim == 2:
                return value.astype(float)
    raise TypeError("no 2-D array found in acquisition; inspect it and fix _image()")


class TemViewScope:
    name = "tem-view"

    def __init__(self, tem: Any):
        self.tem = tem
        self._knobs: dict[str, float] = {"defocus_nm": 0.0, "cs_um": 0.0,
                                         "stage_x_nm": 0.0, "stage_y_nm": 0.0}
        for _, nm, deg in _AB_PAIRS:
            self._knobs[nm] = 0.0
            self._knobs[deg] = 0.0
        self._stage_applied = (0.0, 0.0)   # twin stage position in nm, relative to connect
        self._sync()

    def _sync(self) -> None:
        """Adopt the microscope's reported knobs (not hidden truth; state/aberrations are public)."""
        try:
            state = self.tem.state()
            if "defocus_nm" in state:
                self._knobs["defocus_nm"] = float(state["defocus_nm"])
            if "Cs_um" in state:
                self._knobs["cs_um"] = float(state["Cs_um"])
            ab = state.get("aberrations") or {}
            for key, nm, deg in _AB_PAIRS:
                if key in ab:
                    self._knobs[nm] = float(ab[key])
                if f"{key}a" in ab:
                    self._knobs[deg] = float(ab[f"{key}a"])
        except Exception:  # a restricted microscope may hide some fields; keep last known
            pass

    def set(self, **knobs: float) -> None:
        for name in knobs:
            if name not in self._knobs:
                raise KeyError(f"TemViewScope has no knob {name!r}")
        self._knobs.update({k: float(v) for k, v in knobs.items()})
        if "stage_x_nm" in knobs or "stage_y_nm" in knobs:
            # the twin's stage is relative: move by the requested delta
            dx = self._knobs["stage_x_nm"] - self._stage_applied[0]
            dy = self._knobs["stage_y_nm"] - self._stage_applied[1]
            if dx or dy:
                self.tem.move(dx, dy)
                self._stage_applied = (self._knobs["stage_x_nm"], self._knobs["stage_y_nm"])
        if "defocus_nm" in knobs:
            self.tem.set(defocus_nm=self._knobs["defocus_nm"])
        ab: dict[str, Any] = {}
        for key, nm, deg in _AB_PAIRS:
            if nm in knobs or deg in knobs:
                ab[key] = (self._knobs[nm], self._knobs[deg])
        if "cs_um" in knobs:
            ab["Cs_um"] = self._knobs["cs_um"]
        if ab:
            self.tem.aberrations(**ab)

    def acquire(self) -> np.ndarray:
        return _image(self.tem.acquire())

    def state(self) -> dict[str, float]:
        self._sync()
        return dict(self._knobs)

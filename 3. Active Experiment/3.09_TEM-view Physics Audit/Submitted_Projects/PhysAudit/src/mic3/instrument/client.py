"""Typed, resettable wrapper around ``temview_kit.connect()`` (public API only).

Configurations are flat dicts so that sweeps can address every knob uniformly:

    {"mode": "tem", "kV": 200, "defocus_nm": -100,   # tem.set(...) settings
     "profile.Cc": 2.4, "profile.dE": 0.3,            # instrument profile overrides
     "ab.A1": (5, 30), "ab.Cs_um": 20}                # tem.aberrations(...)

Every acquisition starts from a deterministic baseline (preset profile, pristine specimen area, zeroed residual
aberrations, noise-free unless ``realistic`` is requested), so results do not depend on call history.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mic3.instrument.paths import resolve_vendor_paths

ABERRATION_KEYS = ("A1", "B2", "A2", "A3")

# Baseline knob values applied on reset (before the requested configuration).
BASELINE_SETTINGS: dict[str, Any] = {"realistic": False, "beam": True, "tilt_x_deg": 0, "tilt_y_deg": 0,
                                     # use_preset()/fresh_specimen() do NOT restore these (verified black-box):
                                     # without them, kV, thickness and EELS hardware knobs leak between points.
                                     # Values = factory defaults of a fresh temview_kit session.
                                     "kV": 200, "thickness_nm": 15,
                                     "eels_range": "core", "eels_beta_mrad": 20, "eels_current_pA": 100,
                                     "eels_source": "profile", "eels_detector": "ccd", "dual_eels": False,
                                     "eels_probe": None,
                                     # probe/STEM knobs leak too (verified 2026-12-15); `specimen` (even the same
                                     # one) restores that specimen's default fov, `holder="room"` restores T.
                                     "specimen": "au", "dose": 400, "holder": "room", "convergence_mrad": 22,
                                     "detector": "haadf", "camera_length_mm": 1000}
# Defocus is stored per mode family and Cs_um survives use_preset (and can only be set with the corrector on).
FACTORY_DEFOCUS_NM: dict[str, float] = {"stem": 0, "tem": -4}
FACTORY_CS_UM = 5


def split_config(config: dict[str, Any]) -> tuple[dict, dict, dict]:
    """Split a flat config into (settings, profile overrides, aberrations)."""
    settings, profile, ab = {}, {}, {}
    for key, value in config.items():
        if key.startswith("profile."):
            profile[key.split(".", 1)[1]] = value
        elif key.startswith("ab."):
            name = key.split(".", 1)[1]
            ab[name] = tuple(value) if isinstance(value, (list, tuple)) else value
        else:
            settings[key] = value
    return settings, profile, ab


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class Acquisition:
    """Detector arrays plus what a user can see: calibration, reported optics and the requested config."""

    arrays: dict[str, np.ndarray]
    calibration: dict[str, Any]
    mode: str
    config: dict[str, Any] = field(default_factory=dict)
    reported_optics: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    profile: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    source: str = "temview"

    @property
    def image(self) -> np.ndarray:
        for key in ("image", "pattern", "spectrum", "virtual_image", "hologram", "phase", "datacube"):
            if key in self.arrays:
                return self.arrays[key]
        return next(iter(self.arrays.values()))

    @property
    def pixel_A(self) -> float | None:
        p = self.calibration.get("pixel_A")
        return float(p) if p is not None else None

    def summary(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "mode": self.mode,
            "arrays": {k: list(v.shape) for k, v in self.arrays.items()},
            "calibration": self.calibration,
            "reported_optics": self.reported_optics,
        }


class Instrument:
    """A TEM-view microscope driven through temview_kit's public methods only."""

    def __init__(self, preset: str = "generic200", connect: bool = True):
        self.preset = preset
        self._tem = None
        self.n_acquisitions = 0
        if connect:
            self.connect()

    # -- connection ----------------------------------------------------------------------------------------
    def connect(self):
        if self._tem is None:
            resolve_vendor_paths().activate()
            import temview_kit as tk  # noqa: PLC0415

            self._tem = tk.connect()
        return self._tem

    @property
    def tem(self):
        return self.connect()

    def close(self) -> None:
        if self._tem is not None:
            try:
                self._tem.close()
            finally:
                self._tem = None

    def __enter__(self) -> "Instrument":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- read-only inspection ------------------------------------------------------------------------------
    def info(self) -> dict:
        return self.tem.info()

    def state(self) -> dict:
        return self.tem.state()

    def profile(self) -> dict:
        return self.tem.profile()

    def profile_fields(self) -> dict:
        return self.tem.profile_fields()

    def structure(self) -> dict:
        return self.tem.structure()

    # -- deterministic control -----------------------------------------------------------------------------
    def reset(self, preset: str | None = None) -> None:
        """Preset profile, pristine specimen, zero residual aberrations, noise-free detectors."""
        tem = self.tem
        tem.set(corrector=True)
        tem.aberrations(Cs_um=FACTORY_CS_UM)
        for fam_mode, df in FACTORY_DEFOCUS_NM.items():
            tem.set(mode=fam_mode, defocus_nm=df)
        tem.use_preset(preset or self.preset)
        tem.fresh_specimen()
        tem.set(**BASELINE_SETTINGS)
        tem.aberrations(**{k: (0, 0) for k in ABERRATION_KEYS})

    def configure(self, config: dict[str, Any], reset: bool = True) -> dict[str, Any]:
        """Apply a flat config (see module docstring); returns the instrument's acknowledgements."""
        settings, profile, ab = split_config(config)
        tem = self.tem
        if reset:
            self.reset(config.get("preset") if isinstance(config.get("preset"), str) else None)
        settings.pop("preset", None)
        log: dict[str, Any] = {}
        if profile:
            log["profile"] = tem.set_profile({**tem.profile(), **profile})
        if "mode" in settings:  # mode first: other knobs may be mode-family specific
            log["mode"] = tem.set(mode=settings.pop("mode"))
        if settings:
            log["set"] = tem.set(**settings)
        if ab:
            log["aberrations"] = tem.aberrations(**ab)
        return log

    def acquire(self, config: dict[str, Any] | None = None, steps: int | None = None) -> Acquisition:
        if config is not None:
            self.configure(config)
        raw = self.tem.acquire(steps)
        self.n_acquisitions += 1
        meta = dict(raw.meta or {})
        return Acquisition(
            arrays={k: np.asarray(v) for k, v in raw.arrays.items()},
            calibration=dict(meta.get("calibration") or {}),
            mode=str(meta.get("mode", "")),
            config=copy.deepcopy(config or {}),
            reported_optics=dict(meta.get("optics") or {}),
            state=self.tem.state(),
            profile=self.tem.profile(),
            meta={k: v for k, v in meta.items() if k not in ("state",)},
        )

    def step(self, n: int = 1) -> dict:
        return self.tem.step(n)

    def abtem_request(self, config: dict[str, Any] | None = None, preset: str = "quick", seed: int = 0) -> dict:
        if config is not None:
            self.configure(config)
        return self.tem.abtem_request(preset=preset, seed=seed)

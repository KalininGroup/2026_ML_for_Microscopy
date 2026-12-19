"""Analytic weak-phase-object TEM twin with injectable physics bugs (known-answer tests and the eval benchmark).

Image formation (linear, weak phase object): I(k) = delta(k) + 2 sigma Phi(k) sin(chi(k)) E_t(k) E_s(k), with the
textbook conventions of :mod:`mic3.physics`. ``bugs`` scale or alter single physical terms, so the audit's
detection power and false-positive rate can be measured against ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mic3 import physics
from mic3.instrument.client import Acquisition, split_config

DEFAULT_PROFILE = {"Cc": 1.2, "CsUnc": 1.2, "dE": 0.7, "dVV": 1e-6, "dII": 5e-7, "convTEM": 0.08, "magCal": 1.0}
DEFAULT_SETTINGS = {"mode": "tem", "kV": 200, "defocus_nm": -100.0, "fov_nm": 20.0, "dose": 400.0,
                    "realistic": False, "corrector": False}


@dataclass
class SyntheticTEM:
    n: int = 256
    seed: int = 7
    bugs: dict[str, Any] = field(default_factory=dict)
    n_acquisitions: int = 0
    _frame: int = 0
    _last: dict[str, Any] = field(default_factory=dict)

    def _object(self) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return rng.standard_normal((self.n, self.n))

    def step(self, n: int = 1) -> dict:
        self._frame += n
        return {"frame": self._frame}

    def acquire(self, config: dict[str, Any] | None = None, steps: int | None = None) -> Acquisition:
        if config is None:  # like the real instrument: acquire again with the current settings
            config = self._last
        self._last = dict(config)
        settings, prof, _ = split_config(config)
        s = {**DEFAULT_SETTINGS, **settings}
        p = {**DEFAULT_PROFILE, **prof}
        b = self.bugs
        kV = float(s["kV"])
        lam = physics.wavelength_A(kV)
        px_true = float(s["fov_nm"]) * 10 / self.n
        px_reported = px_true * b.get("magcal_error", 1.0)
        df = float(s["defocus_nm"]) * 10
        cs = (p["CsUnc"] if not s["corrector"] else 0.005) * 1e7 * b.get("cs_scale", 1.0)
        delta = physics.focal_spread_A(p["Cc"], p["dE"], kV, p["dVV"], p["dII"],
                                       dE_is_fwhm=not b.get("dE_fwhm_as_rms", False))
        delta *= b.get("focal_spread_scale", 1.0)
        if b.get("frozen_focal_spread"):
            delta = b["frozen_focal_spread"]
        alpha = p["convTEM"] * 1e-3 * b.get("alpha_scale", 1.0)
        k1 = np.fft.fftfreq(self.n, d=px_true)
        K = np.hypot(*np.meshgrid(k1, k1, indexing="ij"))
        lam_used = physics.wavelength_A(b.get("wavelength_kV", kV))
        chi = physics.chi(K, df, cs, lam_used)
        env = physics.temporal_envelope(K, delta, lam) * physics.spatial_envelope(K, alpha, df, cs, lam)
        phi = np.fft.fft2(self._object())
        img = 1 + np.real(np.fft.ifft2(0.02 * phi * 2 * np.sin(chi) * env))
        if s.get("realistic"):
            n_e = float(s["dose"]) * px_true**2
            rng = np.random.default_rng(1234 if b.get("frozen_noise") else self.seed * 100003 + self._frame)
            img = rng.poisson(np.clip(img, 0, None) * n_e) / n_e
        self.n_acquisitions += 1
        return Acquisition(
            arrays={"image": img.astype(np.float32)},
            calibration={"pixel_A": px_reported},
            mode="tem",
            config=dict(config or {}),
            reported_optics={"wavelength_A": lam, "focal_spread_A": delta},
            state={**s, "Cs_um": cs * 1e-4},
            profile=p,
            source="synthetic",
        )

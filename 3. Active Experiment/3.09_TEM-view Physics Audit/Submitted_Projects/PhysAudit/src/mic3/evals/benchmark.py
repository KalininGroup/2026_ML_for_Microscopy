"""Ground-truth benchmark: analytic twins with exactly one injected physics/convention bug each (or none).

The twins share the image-formation model of :class:`mic3.instrument.synthetic.SyntheticTEM`, so every planner is
scored on the same acquisitions. ``affects`` lists the hypotheses (by key) that *should* detect the bug.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mic3.instrument.synthetic import SyntheticTEM


@dataclass(frozen=True)
class Twin:
    key: str
    description: str
    bugs: dict[str, Any] = field(default_factory=dict)
    affects: tuple[str, ...] = ()

    def make(self, seed: int, n: int = 256) -> SyntheticTEM:
        return SyntheticTEM(n=n, seed=seed, bugs=dict(self.bugs))


TWINS: list[Twin] = [
    Twin("correct", "no injected bug (false-positive control)"),
    Twin("cs_x1.25", "spherical aberration 25 % larger than the knob says", {"cs_scale": 1.25}, ("thon",)),
    Twin("focal_spread_1e_as_rms", "1/e focal spread used where rms is meant (x sqrt 2)",
         {"focal_spread_scale": 2**0.5}, ("temporal",)),
    Twin("dE_fwhm_as_rms", "energy-spread FWHM used as rms (x 2.355)", {"dE_fwhm_as_rms": True}, ("temporal",)),
    Twin("alpha_x2", "illumination semi-angle doubled (full angle used as semi-angle)", {"alpha_scale": 2.0},
         ("spatial",)),
    Twin("nonrel_wavelength", "CTF evaluated with the wavelength for 0.8 x kV (relativistic slip)",
         {"wavelength_kV": 160}, ("thon",)),
    Twin("magcal_5pct", "reported pixel size 5 % off the true one", {"magcal_error": 1.05}, ("thon",)),
    Twin("frozen_noise", "identical shot-noise realisation in every exposure", {"frozen_noise": True}, ("noise",)),
]

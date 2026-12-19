"""What a user can actually log during an experiment: the limited observations given to the twin.

* heater controller temperature (always, 0.1 C resolution) and up to 3 more holder/stage thermistors
  (4 sensors in total, as the challenge allows),
* the cantilever free-resonance shift (PLL), optional,
* the z-piezo line mean of every scan line (topography acts as noise, sigma from the sample),
* sparse position fixes: a short re-scan of a reference strip (Salmons et al. 2010 / Kizu et al. 2020)
  registered against the first one gives (x, y, z) of the tip relative to the sample at that moment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .instrument import TruthRun


@dataclass
class Observations:
    t: np.ndarray
    H: np.ndarray                    # heater controller reading (C)
    sensors: dict                    # placed sensors name -> reading (C), 1 Hz
    f0_t: np.ndarray | None
    f0: np.ndarray | None
    zline: np.ndarray | None         # (N,) z-piezo line mean (nm) or None; one per line_time
    zline_sigma: float
    fix_idx: np.ndarray              # indices into t where a position fix is taken
    fix: np.ndarray                  # (3, n_fix) measured (x, y, z) nm
    fix_sigma: np.ndarray            # (3,)
    setpoint: np.ndarray = field(default=None)


def observe(run: TruthRun, sensors=("H", "B1", "B3", "G2"), use_f0=True, use_zline=True,
            fix_every_s=256.0, fix_start_s=None, zline_sigma=5.0, seed=0, fix_sigma=(3.0, 3.0, 1.0),
            noiseless=False):
    from .instrument import ZeroRNG
    rng = ZeroRNG() if noiseless else np.random.default_rng(seed + 1000)
    t = run.t
    placed = {k: run.sensors[k] for k in sensors if k != "H"}
    zl = None
    if use_zline:
        zl = run.d[2] + rng.normal(0, zline_sigma, len(t))
    start = fix_every_s if fix_start_s is None else fix_start_s
    fix_t = np.arange(start, t[-1] + 1e-9, fix_every_s) if fix_every_s else np.array([])
    fix_idx = np.searchsorted(t, fix_t).astype(int)
    fix_idx = fix_idx[fix_idx < len(t)]
    fs = np.array(fix_sigma)
    fix = run.d[:, fix_idx] + rng.normal(0, 1, (3, len(fix_idx))) * fs[:, None]
    return Observations(t=t, H=run.sensors["H"], sensors=placed,
                        f0_t=run.f0_t if use_f0 else None, f0=run.f0 if use_f0 else None,
                        zline=zl, zline_sigma=zline_sigma, fix_idx=fix_idx, fix=fix, fix_sigma=fs,
                        setpoint=run.setpoint)

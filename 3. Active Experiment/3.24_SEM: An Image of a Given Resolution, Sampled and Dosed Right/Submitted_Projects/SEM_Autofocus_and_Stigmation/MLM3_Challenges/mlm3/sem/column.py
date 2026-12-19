# Adapted from MLM3_Challenges for standalone use.
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .. import edmore

edmore.setup()
from sem_twin import emtwin_column as _ec  # noqa: E402

probe_kernel = _ec.probe_kernel
probe_diameters = _ec.probe_diameters
wavelength = _ec.wavelength

CAL = dict(
    apertures_um=[20.0, 7.0, 10.0, 15.0, 30.0, 60.0, 120.0],      # DP_APERTURE index -> AP_APERTURESIZE
    reference_aperture=0,                                         # 20 um: the aperture of the alpha measurement
    alpha_ref_mrad=7.45607, alpha_ref_kv=20.0, alpha_ref_wd_mm=5.0,
    energy_spread_eV=0.6,
    high_current_factor=4.0,
    booster_kv=8.0, booster_below_kv=20.0,
    eht_kv=(0.02, 30.0),
    condenser_range=_ec.COND_RANGE,
)

_DZ_DEXC_MM = ((1.0, -16.2), (5.0, -8.2), (15.0, -10.4), (30.0, -11.6))


@lru_cache(maxsize=1)
def _column():
    from sem_twin.instrument import load_profile
    return _ec.EmtwinColumn(load_profile())


class GeminiColumn:
    """Probe parameters of the GeminiSEM 500 for a high tension, condenser excitation and aperture (EDMORE)."""

    def __init__(self):
        self.col = _column()

    def probe(self, kv, cond, aperture, high_current, wd_mm):
        """alpha (rad), source-image FWHM (m), current (A), Cs, Cc (m), wavelength (m), dz_dexc (m per unit)."""
        kv = max(float(kv), 0.1)
        p = dict(self.col.probe(kv, float(cond), int(aperture), bool(high_current), float(wd_mm) * 1e-3))
        p["dz_dexc"] = float(np.interp(kv, *zip(*_DZ_DEXC_MM))) * 1e-3
        return p

    def branch(self, kv):
        """Condenser range on which the current falls monotonically with the excitation."""
        return self.col.branch(round(float(kv), 3))

    def condenser_for_current(self, kv, aperture, high_current, current_A):
        """Condenser excitation (on the branch) that gives this probe current."""
        return self.col._cond_for(round(float(kv), 3), int(aperture), bool(high_current), float("%.4g" % current_A))

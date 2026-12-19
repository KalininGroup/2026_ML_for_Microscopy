"""Declared physics priors (smooth, not hard labels). Every constant has a source.

- Graphene knock-on threshold ~86 kV: Meyer et al., PRL 108, 196102 (2012); TEM-view README. The threshold is a
  distribution, not a step (Chirita Mihaila et al. 2019), so we use a logistic in kV with a 10 kV width.
- Critical dose Dc(kV) = Dc300 * (beta(kV)/beta(300))^2 * cryo factor: Egerton (2004, 2012, 2019); TEM-view
  README and js/sim.js critDose(). Dc300 values from TEM-view js/physics.js (public, pinned commit):
  UiO-66 (mof) 12 e/A^2, apoferritin in ice (bio) 5 e/A^2 with cryoProtect 4 at LN2 temperature (README: critical
  dose x3-4 at LN2; proteins lose fine detail after ~20 e/A^2 when cold).
- Au, Si, SrTiO3 are radiolysis-resistant and below their knock-on thresholds at 200 kV for this dose
  (Egerton 2019; challenge README: "Au, Si and SrTiO3 never are beam").
"""
from __future__ import annotations

import numpy as np

M_E_KEV = 510.998950
KNOCKON_KV = {"gr": 86.0}
KNOCKON_WIDTH_KV = 10.0
DC300 = {"mof": 12.0, "bio": 5.0}
CRYO_FACTOR = {"bio": 4.0, "mof": 3.0}  # bio: cryoProtect 4 (physics.js); mof: default factor 3 (sim.js), LN2 holder
BEAM_RESISTANT = ("au", "si", "sto")
N_INTERVALS = 4  # dose accumulated between frame 0 and frame 4


def beta(kV: float) -> float:
    g = 1 + kV / M_E_KEV
    return float(np.sqrt(1 - 1 / g**2))


def critical_dose(specimen: str, kV: float) -> float:
    if specimen not in DC300:
        return np.inf
    return DC300[specimen] * (beta(kV) / beta(300)) ** 2 * CRYO_FACTOR.get(specimen, 1.0)


def knockon_prob(specimen: str, kV: float) -> float:
    if specimen not in KNOCKON_KV:
        return 0.0
    return float(1 / (1 + np.exp(-(kV - KNOCKON_KV[specimen]) / KNOCKON_WIDTH_KV)))


def total_dose(dose_rate: float, frame_interval_s: float = 2.0) -> float:
    return dose_rate * frame_interval_s * N_INTERVALS


def prior_features(meta: dict) -> dict:
    sp, kV = meta["specimen"], float(meta["kV"])
    D = total_dose(meta["dose_rate"], meta.get("frame_interval_s", 2.0))
    Dc = critical_dose(sp, kV)
    return {
        "kV": kV,
        "log_dose_rate": float(np.log10(meta["dose_rate"])),
        "log_counts": float(np.log10(meta["counts_per_px"])),
        "knockon_p": knockon_prob(sp, kV),
        "dose_over_dc": float(D / Dc) if np.isfinite(Dc) else 0.0,
        "radiolysis_q": float(1 - np.exp(-D / Dc)) if np.isfinite(Dc) else 0.0,
        "beam_resistant": float(sp in BEAM_RESISTANT),
        "is_gr": float(sp == "gr"), "is_bio": float(sp == "bio"), "is_mof": float(sp == "mof"),
        "is_crystal": float(sp in BEAM_RESISTANT),
    }

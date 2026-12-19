"""Do secondary electrons from the substrate change the halo story?

buried-bse now also counts secondary electrons (SE) that escape the surface,
after Lin & Joy (2005): one SE per epsilon eV deposited, escaping with
probability 0.5 exp(-z / lambda), calibrated for Si within ~15 % at 5-30 keV.
For lithography, SE that leave the Si enter the resist from below and expose
its bottom few nm. They come in two kinds:

  SE1  made by the primary beam on its way in: within ~lambda (2.7 nm in Si)
       of the beam, so they add to the nanometre-scale core;
  SE2  made by backscattered electrons on their way out: they leave where the
       BSE leave, so they follow the micrometre-wide backscatter halo.

The model gives SE counts per primary electron, not positions, so we split them
statistically: electrons that are absorbed only make SE1 (to a good
approximation); electrons that backscatter make SE1 + SE2. Then
    SE2 per primary ~ eta * (mean SE of BSE electrons - mean SE of absorbed ones).

To compare with exposure, we need the SE energy. The model does not track it;
we bracket the mean SE energy between 2 and 10 eV (typical SE spectra peak at a
few eV, below 50 eV by definition) and compare with the primary beam's energy
deposit in a PMMA film of 30-100 nm (S_PMMA from the Bethe formula of
mc_psf.py, absolute scale from ESTAR-like water values; the ratio is what
matters). Writes results/mc_se.csv.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'third_party'))
from bse_sim import geometry, simulate  # noqa: E402

N = 100_000
J_PMMA = 0.0655   # keV
RHO_PMMA = 1.19   # g/cm3


def s_pmma_ev_per_nm(E_keV):
    """Bethe collision stopping power of PMMA, eV/nm (non-relativistic, Joy-Luo form)."""
    # 7.85e4 * (Z/A) * rho / E * ln(1.166 (E + 0.85 J) / J), keV/cm with E in keV;
    # Z/A of PMMA (C5H8O2) = 54/100.1
    s_kev_cm = 7.85e4 * (54 / 100.1) * RHO_PMMA / E_keV * math.log(1.166 * (E_keV + 0.85 * J_PMMA) / J_PMMA)
    return s_kev_cm * 1e3 / 1e7  # eV/nm


rows = []
for E0 in (10.0, 30.0, 100.0):
    r = simulate(geometry.bulk('Si'), E0, n=N, seed=11, max_step=20.0 if E0 >= 30 else 5.0)
    bse = r.exit_E >= 0.05
    se_b, se_a = r.se[bse].mean(), r.se[~bse].mean()
    eta = bse.mean()
    se2 = eta * (se_b - se_a)
    delta = r.delta()
    for t_nm in (30.0, 100.0):
        primary_eV = s_pmma_ev_per_nm(E0) * t_nm
        for e_se in (2.0, 10.0):
            rows.append(dict(E0_keV=E0, eta=round(eta, 4), delta=round(delta, 4),
                             se1_per_primary=round(delta - se2, 4), se2_per_primary=round(se2, 4),
                             resist_nm=t_nm, se_mean_eV=e_se,
                             primary_deposit_eV=round(primary_eV, 2),
                             se1_share=round((delta - se2) * e_se / primary_eV, 5),
                             se2_share=round(se2 * e_se / primary_eV, 5)))
    print(f'E0 {E0:5.0f} keV  eta {eta:.3f}  delta {delta:.4f}  SE1 {delta - se2:.4f}  SE2 {se2:.4f} per primary'
          f'  | S_PMMA {s_pmma_ev_per_nm(E0):.3f} eV/nm', flush=True)

with open(ROOT / 'results' / 'mc_se.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for rw in rows:
    print(rw)

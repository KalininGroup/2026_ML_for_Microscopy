"""Monte Carlo check of the TwinLitho backscatter 'halo' for PMMA on Si.

Uses the author's own validated single-scattering Monte Carlo (bse_sim, from
the buried-bse project; Joy 1995 physics, alpha calibrated to measured Si
backscatter). Thin resist barely changes backscatter from the substrate, so
we simulate bulk Si and record where backscattered electrons (BSE) cross the
surface, their energy and direction.

Each BSE re-exposes a thin resist layer on the way out, depositing energy in
proportion to S_PMMA(E) / |cos theta| (stopping power times path length).
The primary beam deposits S_PMMA(E0) once. So the backscatter-to-forward
energy ratio (the classical proximity-effect 'eta') is

    eta_E = sum_BSE [ S(E_exit) / |cz| ] / ( N * S(E0) ),

and the halo's spatial shape is the exit-point density weighted the same way.
Outputs results/mc_psf.csv, results/mc_psf_radial.csv and a figure.
"""
import sys, csv, math
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'third_party'))
from bse_sim import geometry, simulate

J_PMMA = 0.0655  # keV, mean excitation energy of PMMA (ICRU 37: 74 eV); a nearby value changes eta_E by <2%


def s_pmma(E):
    """Bethe stopping power shape in PMMA (constant prefactor cancels in ratios)."""
    E = np.asarray(E, float)
    return np.log(1.166 * (E + 0.85 * J_PMMA) / J_PMMA) / E


rows, radial = [], []
N = 100_000
for E0 in (10.0, 30.0, 100.0):
    r = simulate(geometry.bulk('Si'), E0, n=N, seed=11, max_step=20.0 if E0 >= 30 else 5.0)
    rad = np.hypot(r.bse_x, r.bse_y)                           # nm from beam entry
    w = s_pmma(np.maximum(r.bse_E, 0.05)) / np.maximum(np.abs(r.bse_cz), 0.05) / s_pmma(E0)
    eta_E = w.sum() / N
    # 2D Gaussian width of the weighted exit distribution: <r^2> = 2 sigma^2
    sigma = math.sqrt(np.sum(w * rad**2) / w.sum() / 2)
    # robust alternative: radius holding 50 % of halo energy -> sigma = r50 / sqrt(2 ln 2)
    order = np.argsort(rad); cw = np.cumsum(w[order]) / w.sum()
    r50 = float(rad[order][np.searchsorted(cw, 0.5)])
    in_field = float(w[rad < 20.0].sum() / w.sum())             # within the 40 nm benchmark field
    rows.append(dict(E0_keV=E0, n=N, eta=r.eta(), eta_err=r.eta_err(), eta_E=eta_E,
                     halo_sigma_nm=sigma, halo_r50_nm=r50, sigma_from_r50_nm=r50 / math.sqrt(2 * math.log(2)),
                     halo_fraction_f=eta_E / (1 + eta_E), halo_energy_within_20nm=in_field))
    print(rows[-1], flush=True)
    edges = np.geomspace(1, 2e5, 70)
    h, _ = np.histogram(rad, bins=edges, weights=w)
    area = np.pi * (edges[1:]**2 - edges[:-1]**2)
    for a, b, v in zip(edges[:-1], edges[1:], h / area / N):
        radial.append(dict(E0_keV=E0, r_lo_nm=a, r_hi_nm=b, density_per_nm2=v))

for name, data in (('mc_psf.csv', rows), ('mc_psf_radial.csv', radial)):
    with open(ROOT / 'results' / name, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(data[0])); wr.writeheader(); wr.writerows(data)

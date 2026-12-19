"""CT-QMC reference cascades of L. Crippa (theory/qmc of the dataset) as TheoryCascade objects.

Files hold three columns: occupation = nu + 12, omega (meV), total local A. They carry no f/c split, so the
whole spectral function goes into Af and Ac is zero. Folders used here (see theory/qmc/README.md):
  cascade_plot_2: THF model, no strain, 11.6 K, symmetric phase (same model as the IPT grid, accurate solver)
  cascade_plot_3: THF model, 0.15 % heterostrain with lattice relaxation, 11.6 K, symmetric phase
"""
import numpy as np
from cascade_hunters.io import data_dir
from cascade_hunters._pseudoexp import TheoryCascade

QMC = {
    "qmc_unstrained": ("cascade_plot_2", "aw_tot.dat", "CT-QMC, THF, no strain, 11.6 K"),
    "qmc_strained": ("cascade_plot_3", "aw_tot.dat", "CT-QMC, THF, 0.15 % heterostrain + relaxation, 11.6 K"),
}


def load_qmc(key, row_step=0.1):
    folder, fname, desc = QMC[key]
    a = np.loadtxt(data_dir() / "theory" / "qmc" / folder / fname)
    occ = np.round(a[:, 0], 4)
    w = np.round(a[:, 1], 4)
    uo, uw = np.unique(occ), np.unique(w)
    A = np.full((uo.size, uw.size), np.nan)
    A[np.searchsorted(uo, occ), np.searchsorted(uw, w)] = a[:, 2]
    assert not np.isnan(A).any(), "QMC grid not complete"
    nu = uo - 12.0
    assert np.allclose(uw, -uw[::-1]) and np.allclose(np.diff(uw), uw[1] - uw[0]), "omega grid not uniform/symmetric"
    # rows nearest to the 0.1 filling grid of the IPT cascades, so both theories enter the search on equal footing
    target = np.round(np.arange(-3.9, 3.9001, row_step), 3)
    pick = np.unique(np.abs(nu[None, :] - target[:, None]).argmin(1))
    return TheoryCascade(uw, nu[pick], A[pick], np.zeros_like(A[pick]),
                         dict(name=key, source=f"theory/qmc/{folder}", desc=desc, T=11.6, rows_nu_exact=nu[pick].tolist()))

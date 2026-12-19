"""Theory library: the 86 IPT grid cascades (particle-hole mirrored) plus optional reference cascades.

Reference cascades (never candidates in the scored task): the CT-QMC map of L. Crippa (cascade_plot_2, THF model,
no strain, 11.6 K, symmetric phase) and off-grid IPT runs made with tbg-ipt. All are stored on the IPT energy grid
(dw = 0.25 meV) cropped to |w| <= wcrop.
"""
from pathlib import Path
import numpy as np
import cascade_hunters as ch
from cascade_hunters.io import data_dir
from cascade_hunters._pseudoexp import TheoryCascade, broaden

# The QMC reference is the model of Rai, Crippa et al., PRX 14, 031045 (2024): Song-Bernevig THF parameters at
# theta = 1.05 deg, w0/w1 = 0.8 (U1 = 57.95 meV, i.e. eps = 6 in the grid convention, xi = 10 nm). The data release
# does not restate these numbers; tbg-ipt's README gives the same set as its default and compares it with this file.
QMC_POINT = dict(theta=1.05, eps=6.0, w0w1=0.8)


def mirror(nu, A_list):
    """Add nu < 0 by particle-hole symmetry A(w, -nu) = A(-w, nu) (symmetric w grid assumed)."""
    neg = nu > 1e-9
    return (np.concatenate([-nu[neg][::-1], nu]),
            [np.concatenate([A[neg][::-1, ::-1], A]) for A in A_list])


class Library:
    def __init__(self, wcrop=110.0, names=None):
        idx = ch.theory_index()
        if names is not None:
            idx = [r for r in idx if r["name"] in set(names)]
        self.items = []
        for r in idx:
            th = ch.load_theory(r["name"])
            sel = np.abs(th.w) <= wcrop + 1e-9
            self.w = np.asarray(th.w[sel], float)
            self.items.append(dict(name=r["name"], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], kind="ipt-grid",
                                   nu=np.asarray(th.nu, float), Af=th.Af[:, sel], Ac=th.Ac[:, sel]))
        if not self.items:                                   # reference-only library
            self.w = np.round(np.arange(-wcrop, wcrop + 1e-9, 0.25), 6)
        self.dw = float(self.w[1] - self.w[0])
        self.w0 = float(self.w[0])
        self.wcrop = wcrop

    def __len__(self):
        return len(self.items)

    @property
    def names(self):
        return [it["name"] for it in self.items]

    def labels(self):
        """(n, 3) array of theta, eps, w0w1."""
        return np.array([[it["theta"], it["eps"], it["w0w1"]] for it in self.items], float)

    def add(self, name, nu, w, Af, Ac, kind, theta=np.nan, eps=np.nan, w0w1=np.nan, mirrored=False):
        """Add a reference cascade given on any uniform w grid (linear interpolation onto the library grid)."""
        nu = np.asarray(nu, float)
        order = np.argsort(nu)
        nu, Af, Ac = nu[order], np.asarray(Af, float)[order], np.asarray(Ac, float)[order]
        if not mirrored:
            Af = np.array([np.interp(self.w, w, a) for a in Af]); Ac = np.array([np.interp(self.w, w, a) for a in Ac])
            nu, (Af, Ac) = mirror(nu, [Af, Ac])
        else:
            Af = np.array([np.interp(self.w, w, a) for a in Af]); Ac = np.array([np.interp(self.w, w, a) for a in Ac])
        self.items.append(dict(name=name, theta=theta, eps=eps, w0w1=w0w1, kind=kind, nu=nu, Af=Af, Ac=Ac))
        return len(self.items) - 1

    def cascade(self, k):
        """Official TheoryCascade object of item k (for the public forward model)."""
        it = self.items[k]
        return TheoryCascade(self.w, it["nu"], it["Af"], it["Ac"], dict(name=it["name"]))

    def rows(self, k, T_exp, V_mod, sigma_E, r_cf):
        """Broadened spectra (n_rows, n_w) of item k with the official resolution kernels."""
        it = self.items[k]
        with np.errstate(over="ignore"):                     # cosh overflow in the sub-kelvin thermal kernel -> 0
            return broaden(it["Af"] + r_cf * it["Ac"], self.w, T_exp, V_mod, sigma_E)


def load_qmc(which="cascade_plot_2", legacy_order=False):
    """CT-QMC local spectral function: nu (sorted), w [meV], A_tot (n_nu, n_w). Total = f + c, arbitrary scale.

    The file is a list of (occupancy, energy, A) rows in blocks of constant occupancy, but the blocks are not all in
    increasing occupancy (in cascade_plot_2, seven of 325 blocks near nu = +-0.66 are out of order; found by Codex,
    2026-12-17T15:45Z). Rows are therefore sorted by (occupancy, energy) before reshaping. `legacy_order=True`
    reproduces the earlier behaviour (reshape in file order), which entered the QMC control used for the eps
    uncertainty of the sealed table; it exists only to reproduce that table.
    """
    d = np.loadtxt(data_dir() / "theory/qmc" / which / "aw_tot.dat")
    occ = np.unique(d[:, 0]); w = np.unique(d[:, 1])
    assert d.shape[0] == len(occ) * len(w)
    if not legacy_order:
        d = d[np.lexsort((d[:, 1], d[:, 0]))]
        assert np.array_equal(d[:, 0], np.repeat(occ, len(w))) and np.array_equal(d[:, 1], np.tile(w, len(occ))), \
            "CT-QMC file is not a full occupancy x energy grid"
    return occ - 12.0, w, d[:, 2].reshape(len(occ), len(w))


def load_run_npz(path):
    """Off-grid tbg-ipt run packed as nu, w, Af, Ac (nu >= 0, converged points only)."""
    with np.load(Path(path), allow_pickle=False) as r:
        return np.asarray(r["nu"], float), np.asarray(r["w"], float), np.asarray(r["Af"], float), np.asarray(r["Ac"], float)


def add_qmc(lib, name="qmc_thf_11.6K", legacy_order=False):
    nu, w, A = load_qmc(legacy_order=legacy_order)
    return lib.add(name, nu, w, A, np.zeros_like(A), kind="ct-qmc", mirrored=True, **QMC_POINT)


def add_run(lib, path, name, theta, eps, w0w1):
    nu, w, Af, Ac = load_run_npz(path)
    return lib.add(name, nu, w, Af, Ac, kind="ipt-offgrid", theta=theta, eps=eps, w0w1=w0w1)

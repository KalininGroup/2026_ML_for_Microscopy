"""Check MACE's Si-C stiffness against measured vibrations of Si in graphene.

DFT phonon calculations, validated by atom-resolved vibrational EELS, put the in-plane
phonon density of states projected on a substitutional Si (Si-C3) at a peak near 55 meV
(Bao et al. 2023, arXiv:2310.08399). Here the same quantity is computed with MACE-MP-0:
the Hessian of all atoms within R_DYN of the Si is built by finite differences (atoms
further out held fixed), mass-weighted and diagonalised; the Si in-plane projected DOS is
the eigenvector weight on Si (x, y), broadened by 8 meV (as in Bao et al.). Holding the
outer atoms fixed and the small region distort absolute energies (the C optical peak comes out
at ~142 meV instead of graphene's 196 meV), so the check compares the Si peak after scaling
all energies so that the C optical peak sits at 196 meV, i.e. the Si/C frequency ratio.

Usage: python si_phonons.py <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

R_DYN = 5.0
STEP = 0.01
HBAR_EV_S = 6.582119569e-16
AMU = 1.66053906660e-27
EV = 1.602176634e-19


def main(out_dir):
    from mace.calculators import mace_mp
    out_dir = Path(out_dir)
    calc = mace_mp(model="medium", default_dtype="float64", device="cpu")
    at = read(out_dir / "results" / "mace_si_graphene_relaxed.xyz")
    at.calc = calc
    i_si = at.get_chemical_symbols().index("Si")
    cell = np.diag(at.cell)
    d = at.positions - at.positions[i_si]
    d[:, :2] -= cell[:2] * np.round(d[:, :2] / cell[:2])
    dyn = np.where(np.linalg.norm(d, axis=1) < R_DYN)[0]
    n = len(dyn)
    hess_file = out_dir / "results" / "si_hessian.npz"
    if hess_file.exists() and np.array_equal(np.load(hess_file)["dyn"], dyn):
        H = np.load(hess_file)["H"]
        loop = []
    else:
        H = np.zeros((3 * n, 3 * n))
        loop = list(enumerate(dyn))
    for a, i in loop:
        for c in range(3):
            t = at.copy(); t.calc = calc
            t.positions[i, c] += STEP
            fp = t.get_forces()[dyn].reshape(-1)
            t.positions[i, c] -= 2 * STEP
            fm = t.get_forces()[dyn].reshape(-1)
            H[3 * a + c] = -(fp - fm) / (2 * STEP)
    H = 0.5 * (H + H.T)
    np.savez(out_dir / "results" / "si_hessian.npz", H=H, dyn=dyn)
    m = np.repeat(at.get_masses()[dyn], 3)
    D = H / np.sqrt(np.outer(m, m))                          # eV / (A^2 amu)
    w2, vec = np.linalg.eigh(D)
    omega = np.sqrt(np.clip(w2, 0, None) * EV / (1e-20 * AMU))  # rad/s
    E = HBAR_EV_S * omega * 1e3                              # meV
    a_si = int(np.where(dyn == i_si)[0][0])
    w_inplane = vec[3 * a_si, :] ** 2 + vec[3 * a_si + 1, :] ** 2
    w_out = vec[3 * a_si + 2, :] ** 2
    grid = np.linspace(0, 220, 1101)
    s = 8 / 2.355
    broad = lambda wt: (wt[None] * np.exp(-(grid[:, None] - E[None]) ** 2 / (2 * s ** 2))).sum(1)
    pin, pout = broad(w_inplane), broad(w_out)
    # calibration of the same procedure on C: in-plane DOS of the second-shell C (2.3-2.7 A from Si),
    # whose highest peak should sit near the graphene optical (G-band) energy, 196 meV (1580 cm^-1)
    c2 = [k for k, i in enumerate(dyn) if 2.3 < np.linalg.norm(d[i, :2]) < 2.7]
    wc = sum(vec[3 * k, :] ** 2 + vec[3 * k + 1, :] ** 2 for k in c2)
    pc = broad(wc)
    hi = grid > 120
    res = dict(n_dynamic_atoms=int(n), Si_inplane_peak_meV=float(grid[np.argmax(pin)]),
               Si_out_of_plane_peak_meV=float(grid[np.argmax(pout)]),
               Si_inplane_mean_meV=float((w_inplane * E).sum() / w_inplane.sum()),
               C_shell2_optical_peak_meV=float(grid[hi][np.argmax(pc[hi])]), C_optical_reference_meV=196.0,
               calibration_factor_C=float(196.0 / grid[hi][np.argmax(pc[hi])]),
               Si_inplane_peak_calibrated_meV=float(grid[np.argmax(pin)] * 196.0 / grid[hi][np.argmax(pc[hi])]),
               Si_over_C_ratio_MACE=float(grid[np.argmax(pin)] / grid[hi][np.argmax(pc[hi])]),
               Si_over_C_ratio_reference=55.0 / 196.0,
               reference_DFT_vEELS_meV=55.0, reference="Bao et al. 2023, arXiv:2310.08399",
               grid_meV=grid[::5].tolist(), pdos_Si_inplane=pin[::5].tolist(), pdos_Si_out=pout[::5].tolist())
    (out_dir / "results" / "si_phonons.json").write_text(json.dumps(res, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cal = res["calibration_factor_C"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(grid * cal, pin / pin.max(), color="#E8743B", label="Si in-plane (MACE)")
    ax.plot(grid * cal, pc / pc.max(), color="0.45", label="C, second ring, in-plane (MACE)")
    ax.axvline(55, color="#E8743B", ls="--", lw=1, label="Si reference: DFT + vibrational EELS, 55 meV")
    ax.axvline(196, color="0.45", ls="--", lw=1, label="C reference: graphene G band, 196 meV")
    ax.set_xlabel(f"phonon energy (meV), MACE energies scaled by {cal:.2f} so the C optical peak sits at 196 meV")
    ax.set_ylabel("projected DOS (norm.)")
    ax.set_title(f"Si vibration check: calibrated MACE Si peak {res['Si_inplane_peak_calibrated_meV']:.0f} meV vs 55 meV measured",
                 fontsize=10)
    ax.set_xlim(0, 260); ax.legend(fontsize=7, loc="upper center"); fig.tight_layout()
    fig.savefig(out_dir / "figures" / "fig7_si_phonons.png", dpi=150)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])

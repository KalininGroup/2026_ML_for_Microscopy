"""Lattice spring model of substitutional Si in graphene, as seen in projection.

The sheet is a 2D valence force field (the plane the microscope sees):

    E = sum_bonds  k_b/2 (r - L_b)^2  +  sum_angles  k_theta/2 (theta - 120 deg)^2

C-C terms are fixed to an independent first-principles force field (Kalosakas et al. 2013,
arXiv:1211.5095): k_CC = 2 D a^2 = 43.8 eV/A^2 (Morse D = 5.7 eV, a = 1.96 1/A),
L_CC = 1.42 A, k_theta = 7.0 eV/rad^2. One C is replaced by Si, whose three bonds are springs
with stiffness k_s and natural (projected) length L_s.

Linear response: the three neighbours are pushed out by u1 = F / K_lat, where F is the
outward force of each Si-C spring and K_lat the lattice stiffness seen by a symmetric
three-fold push. The measured push therefore fixes F (and K_lat follows from the C-C
force field). k_s and L_s enter only through F = k_s (L_s - a - u1): one extra number is
needed to separate them, here k_s from MACE-MP-0 (see mace_ks()).

Usage: python springs.py <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

A_CC = 1.42
K_CC = 2 * 5.7 * 1.96 ** 2          # 43.8 eV/A^2
K_THETA = 7.0                       # eV/rad^2
SHELLS = np.array([1.0, np.sqrt(3), 2.0, np.sqrt(7), 3.0, 2 * np.sqrt(3), np.sqrt(13)])


def sheet2d(nx, ny, a=A_CC):
    """Periodic 2D graphene (orthorhombic cell, 4 atoms, armchair along x)."""
    b = np.sqrt(3) * a
    base = np.array([[0, 0], [a, 0], [1.5 * a, b / 2], [2.5 * a, b / 2]])
    pos = np.array([bb + [i * 3 * a, j * b] for i in range(nx) for j in range(ny) for bb in base])
    cell = np.array([nx * 3 * a, ny * b])
    return pos, cell


def topology(pos, cell, a=A_CC):
    d = pos[None] - pos[:, None]
    d -= cell * np.round(d / cell)
    r = np.linalg.norm(d, axis=-1)
    i, j = np.where((r > 0.1) & (r < 1.2 * a))
    bonds = np.stack([i[i < j], j[i < j]], 1)
    nbr = [j[i == k] for k in range(len(pos))]
    angles = np.array([(n[p], c, n[q]) for c, n in enumerate(nbr) for p in range(3) for q in range(p + 1, 3)])
    return bonds, angles


class Lattice:
    def __init__(self, nx=24, ny=40, a=A_CC):
        self.pos0, self.cell = sheet2d(nx, ny, a)
        self.bonds, self.angles = topology(self.pos0, self.cell, a)
        self.a = a
        c = self.cell / 2
        self.i_si = int(np.argmin(np.linalg.norm(self.pos0 - c, axis=1)))
        self.cell_t = torch.tensor(self.cell)

    def _vec(self, x, i, j):
        d = x[j] - x[i]
        return d - self.cell_t * torch.round(d / self.cell_t)

    def relax(self, k_s, L_s, k_theta_si=K_THETA, k_cc=K_CC, k_theta=K_THETA, L_cc=A_CC, si=None):
        """Minimise the energy with Si at site(s) si (default: the central site)."""
        si = [self.i_si] if si is None else list(si)
        is_si = np.zeros(len(self.pos0), bool); is_si[si] = True
        b_si = torch.tensor(is_si[self.bonds].any(1))
        kb = torch.where(b_si, torch.tensor(float(k_s)), torch.tensor(float(k_cc)))
        Lb = torch.where(b_si, torch.tensor(float(L_s)), torch.tensor(float(L_cc)))
        ka = torch.where(torch.tensor(is_si[self.angles[:, 1]]), torch.tensor(float(k_theta_si)),
                         torch.tensor(float(k_theta)))
        bi, bj = torch.tensor(self.bonds[:, 0]), torch.tensor(self.bonds[:, 1])
        al, ac, ar = (torch.tensor(self.angles[:, k]) for k in range(3))
        x = torch.tensor(self.pos0.copy(), requires_grad=True)
        th0 = 2 * np.pi / 3

        def energy():
            r = self._vec(x, bi, bj).norm(dim=1)
            v1, v2 = self._vec(x, ac, al), self._vec(x, ac, ar)
            cos = (v1 * v2).sum(1) / (v1.norm(dim=1) * v2.norm(dim=1))
            th = torch.acos(torch.clamp(cos, -1 + 1e-12, 1 - 1e-12))
            return 0.5 * (kb * (r - Lb) ** 2).sum() + 0.5 * (ka * (th - th0) ** 2).sum()

        opt = torch.optim.LBFGS([x], lr=1, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-14,
                                history_size=50, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(); e = energy(); e.backward(); return e
        for _ in range(4):
            opt.step(closure)
        return x.detach().numpy()

    def shell_push(self, pos, centre=None):
        """Mean in-plane displacement of shells 1-7 around the centre (relaxed minus ideal)."""
        c = self.i_si if centre is None else centre
        d = pos - pos[c]; d -= self.cell * np.round(d / self.cell)
        d0 = self.pos0 - self.pos0[c]; d0 -= self.cell * np.round(d0 / self.cell)
        r, r0 = np.linalg.norm(d, axis=1), np.linalg.norm(d0, axis=1)
        out = []
        for s in SHELLS * self.a:
            m = np.abs(r0 - s) < 0.05
            out.append(float((r[m] - r0[m]).mean()))
        return np.array(out)


def response(lat, k_s=K_CC):
    """Shell profile and lattice stiffness for a small misfit (linear regime)."""
    dL = 0.05
    pos = lat.relax(k_s, lat.a + dL)
    u = lat.shell_push(pos)
    F = k_s * (dL - u[0])                     # force in each Si-C spring
    return u / u[0], F / u[0]                 # shape, K_lat (eV/A^2)


def mace_ks(out_dir):
    """Si-C and C-C bond stiffness from MACE-MP-0 by a 'breathing' scan.

    The three neighbours of a centre atom are moved along their bonds by +-delta with all
    other atoms fixed. Comparing the curvature around Si with that around a C far from Si
    (same scan in the pristine sheet) removes most of the contribution of the neighbours'
    other bonds: d2E_Si - d2E_C ~ 3 (k_SiC - k_CC). k_CC itself comes from uniform strain of
    pristine graphene, where angles do not change: d2E/da2 per atom = 1.5 k_CC.
    """
    from ase.io import read
    from mace.calculators import mace_mp
    sys.path.insert(0, str(Path(__file__).parent))
    from mace_ref import graphene_sheet
    calc = mace_mp(model="medium", default_dtype="float64", device="cpu")

    scan = np.linspace(1.39, 1.46, 15)
    e = []
    for a in scan:
        s = graphene_sheet(2, 3, a_cc=a); s.calc = calc
        e.append(s.get_potential_energy() / len(s))
    c2 = np.polyfit(scan, e, 2)[0]
    k_cc = 2 * c2 / 1.5

    def breathing(atoms, c):
        cell = np.diag(atoms.cell)
        d = atoms.positions - atoms.positions[c]
        d[:, :2] -= cell[:2] * np.round(d[:, :2] / cell[:2])
        r = np.linalg.norm(d, axis=1); nn = np.argsort(r)[1:4]
        unit = d[nn] / r[nn, None]
        deltas = np.linspace(-0.04, 0.04, 9); en = []
        for dl in deltas:
            t = atoms.copy(); t.calc = calc
            t.positions[nn] += dl * unit
            en.append(t.get_potential_energy())
        return 2 * np.polyfit(deltas, en, 2)[0], float(r[nn].mean())

    relaxed = read(Path(out_dir) / "results" / "mace_si_graphene_relaxed.xyz")
    i_si = int(np.where(np.array(relaxed.get_chemical_symbols()) == "Si")[0][0])
    d2_si, r_si = breathing(relaxed, i_si)
    pristine = relaxed.copy(); pristine[i_si].symbol = "C"
    from mace_ref import graphene_sheet as gs
    ref = gs(8, 14, a_cc=json.loads((Path(out_dir) / "results" / "mace_si_graphene.json").read_text())["C_C_eq_MACE_A"])
    d2_c, _ = breathing(ref, 100)
    k_sic = k_cc + (d2_si - d2_c) / 3
    return dict(k_CC_MACE=float(k_cc), d2E_breathing_Si=float(d2_si), d2E_breathing_C=float(d2_c),
                k_SiC_MACE_3D=float(k_sic), r_SiC_3D=r_si)


def mace_shells_1_7(out_dir):
    """Projected push of shells 1-7 in the MACE relaxation (relaxed minus ideal)."""
    from ase.io import read
    sys.path.insert(0, str(Path(__file__).parent))
    from mace_ref import graphene_sheet
    m = json.loads((out_dir / "results" / "mace_si_graphene.json").read_text())
    at = read(out_dir / "results" / "mace_si_graphene_relaxed.xyz")
    a = m["C_C_eq_MACE_A"]
    ideal = graphene_sheet(8, 14, a_cc=a).positions
    i = at.get_chemical_symbols().index("Si")
    cell = np.diag(at.cell)[:2]

    def rr(p):
        d = p[:, :2] - p[i, :2]; d -= cell * np.round(d / cell); return np.linalg.norm(d, axis=1)
    r, r0 = rr(at.positions), rr(ideal)
    return [float((r[np.abs(r0 - s) < 0.05] - r0[np.abs(r0 - s) < 0.05]).mean()) for s in SHELLS * a]


def main(out_dir):
    out_dir = Path(out_dir)
    lat = Lattice()
    shape, K_lat = response(lat)
    strain = json.loads((out_dir / "results" / "strain.json").read_text())
    mace = json.loads((out_dir / "results" / "mace_si_graphene.json").read_text())
    res = dict(K_CC=K_CC, K_THETA=K_THETA, lattice_shape=shape.tolist(), K_lat_eV_A2=float(K_lat))

    mk = out_dir / "results" / "mace_ks.json"
    if not mk.exists():
        mk.write_text(json.dumps(mace_ks(out_dir), indent=2))
    ks = json.loads(mk.read_text())
    res["mace_ks"] = ks
    tilt = np.arccos(mace["Si_C_projected_A"] / mace["Si_C_3D_A"])
    k_s_proj = ks["k_SiC_MACE_3D"] * np.cos(tilt) ** 2   # in-plane stiffness of a tilted bond
    res["Si_C_tilt_deg"] = float(np.degrees(tilt))
    res["k_s_inplane_eV_A2"] = float(k_s_proj)

    for key in ("P", "G"):
        u1, e1 = strain[key]["u_A"][0], strain[key]["err_A"][0]
        F = K_lat * u1
        L_s = A_CC + u1 + F / k_s_proj
        res[key] = dict(u1_A=u1, F_eV_A=float(F), F_err=float(K_lat * e1), L_s_projected_A=float(L_s),
                        L_s_err=float(e1 * (1 + K_lat / k_s_proj)),
                        predicted_shells_A=(shape * u1).tolist(), measured_shells_A=strain[key]["u_A"])
        # back to 3D with the MACE tilt: bond length, force along the bond, natural length
        r3 = (A_CC + u1) / np.cos(tilt)
        F_bond = F / np.cos(tilt)
        res[key].update(r_SiC_3D_A=float(r3), F_bond_eV_A=float(F_bond),
                        L0_SiC_3D_A=float(r3 + F_bond / ks["k_SiC_MACE_3D"]))
    mshell = mace_shells_1_7(out_dir)
    res["MACE"] = dict(u1_A=mshell[0], F_eV_A=float(K_lat * mshell[0]), shells_A=mshell)
    (out_dir / "results" / "springs.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])

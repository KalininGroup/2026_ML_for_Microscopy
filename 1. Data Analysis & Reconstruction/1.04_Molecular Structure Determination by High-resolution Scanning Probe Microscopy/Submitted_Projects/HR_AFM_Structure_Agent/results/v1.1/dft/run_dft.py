"""B3LYP/def2-SVP on planar MMFF geometries; writes xyz, ESP-fitted charges and an ESP cube (a.u.)."""
import sys, json, time, numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from pyscf import gto, dft, lib
from pyscf.tools import cubegen
lib.num_threads(2)
MOLS = {
 "triphenylene": "c1ccc2c(c1)c1ccccc1c1ccccc21",
 "TOAT": "O=C1c2cccc3c2N2c4c1cccc4C(=O)c1cccc(C3=O)c12",
 "TOAT-Cl-2Br": "O=C1c2cc(Cl)cc3c2N2c4c1cc(Br)cc4C(=O)c1cc(Br)cc(C3=O)c12",
 "PTCDA": "O=C1OC(=O)c2ccc3c4ccc5C(=O)OC(=O)c6ccc(c7ccc1c2c37)c4c56",
 "H2Pc": "C1=CC=C2C(=C1)C3=NC4=C5C=CC=CC5=C(N4)N=C6C7=CC=CC=C7C(=N6)N=C8C9=CC=CC=C9C(=N8)N=C2N3",
}
def geom(smi):
    m = Chem.AddHs(Chem.MolFromSmiles(smi)); AllChem.EmbedMolecule(m, randomSeed=7); AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    x = m.GetConformer().GetPositions(); x -= x.mean(0)
    u, s, vt = np.linalg.svd(x); x = x @ vt.T; x[:, 2] = 0.0   # rotate into xy plane, flatten
    return [a.GetSymbol() for a in m.GetAtoms()], x
def esp_charges(mol, dm, nshell=4, extra=None):
    from pyscf.data import radii
    pts = []
    rng = np.random.default_rng(0)
    for scale in (1.4, 1.6, 1.8, 2.0):
        for i, c in enumerate(mol.atom_coords()):
            r = radii.VDW[gto.charge(mol.atom_symbol(i))] * scale
            v = rng.normal(size=(60, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
            pts.append(c + r * v)
    pts = np.vstack(pts)
    # drop points inside any scaled vdW sphere
    rv = np.array([radii.VDW[gto.charge(mol.atom_symbol(i))] for i in range(mol.natm)])
    d = np.linalg.norm(pts[:, None] - mol.atom_coords()[None], axis=2)
    pts = pts[(d >= 1.39 * rv[None]).all(1)]
    V = np.zeros(len(pts))
    for i0 in range(0, len(pts), 600):
        p = pts[i0:i0 + 600]
        Vn = sum(mol.atom_charge(j) / np.linalg.norm(p - mol.atom_coord(j), axis=1) for j in range(mol.natm))
        Ve = np.einsum('gij,ij->g', mol.intor('int1e_grids', grids=p), dm)
        V[i0:i0 + 600] = Vn - Ve
    sites = mol.atom_coords() if extra is None or len(extra)==0 else np.vstack([mol.atom_coords(), extra])
    A = 1.0 / np.linalg.norm(pts[:, None] - sites[None], axis=2)
    n = len(sites); M = np.zeros((n + 1, n + 1)); M[:n, :n] = A.T @ A; M[:n, n] = M[n, :n] = 1
    q = np.linalg.solve(M, np.r_[A.T @ V, 0.0])[:n]
    rms = np.sqrt(np.mean((A @ q - V) ** 2))
    return q, rms, len(pts)
names = sys.argv[1:] or list(MOLS)
for name in names:
    t = time.time(); el, x = geom(MOLS[name])
    open(f"{name}.xyz", "w").write(f"{len(el)}\n{name} planar MMFF (Angstrom)\n" + "".join(f"{e} {a:.4f} {b:.4f} {c:.4f}\n" for e, (a, b, c) in zip(el, x)))
    mol = gto.M(atom=list(zip(el, x)), basis="def2-svp", unit="Angstrom", verbose=0)
    mf = dft.RKS(mol).density_fit(); mf.xc = "b3lyp"; mf.conv_tol = 1e-7; mf.max_cycle = 100; mf.kernel()
    dm = mf.make_rdm1()
    q0, rms0, npts = esp_charges(mol, dm)
    # sigma-hole extra points: off-site charge on each halogen along the C-X bond (Br 1.6 A, Cl 1.5 A from X)
    xyz = mol.atom_coords(); ep = []; ep_info = []
    for i, e in enumerate(el):
        if e in ("Cl", "Br"):
            j = min((k for k in range(len(el)) if k != i and el[k] == "C"), key=lambda k: np.linalg.norm(xyz[k]-xyz[i]))
            u = (xyz[i]-xyz[j]) / np.linalg.norm(xyz[i]-xyz[j]); d = (1.6 if e == "Br" else 1.5) / 0.529177
            ep.append(xyz[i] + d*u); ep_info.append({"on_atom": i, "element": e})
    if ep:
        q, rms, _ = esp_charges(mol, dm, extra=np.array(ep))
    else:
        q, rms = q0, rms0
    import os
    if os.getenv("CUBE"): cubegen.mep(mol, f"{name}_esp.cube", dm, resolution=0.25/0.529177, margin=5.0/0.529177)
    json.dump({"molecule": name, "method": "B3LYP/def2-SVP (density fitting), planar MMFF geometry",
               "energy_Ha": mf.e_tot, "converged": bool(mf.converged), "esp_fit_rms_au": rms, "esp_fit_rms_atoms_only_au": rms0, "extra_points_bohr": [list(map(float, p)) for p in ep], "extra_points": ep_info, "esp_points": npts,
               "elements": el, "charges_esp_atoms_only": [round(float(v), 4) for v in q0], "charges_esp": [round(float(v), 4) for v in q], "seconds": round(time.time() - t)},
              open(f"{name}_charges.json", "w"), indent=1)
    print(name, "converged", mf.converged, "E", round(mf.e_tot, 4), "rms", round(rms, 5), "s", round(time.time() - t), flush=True)

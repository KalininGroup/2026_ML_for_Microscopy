"""DFT electrostatics mode ("dft") for the closed-set scripts (v1.1, offline, no API calls).

Geometry from the DFT xyz as-is (planar MMFF used for the DFT), ESP charges 'charges_esp' instead of Gasteiger,
including the halogen sigma-hole extra points as charge-only sites (in the electrostatic field, NOT in the LJ
field). Same CO tip (monopole q = -0.05 e), same heights, same ppafm parameters as hrafm.simulate.

  python scripts/dft_es.py variants        # compute DFT charges for the TOAT-Cl-2Br per-site variants

The DFT recipe (B3LYP/def2-SVP, density fitting, ESP fit, extra points at 1.5 Å Cl / 1.6 Å Br) is copied from
results/v1.1/dft/run_dft.py (the one that produced the 5 parent molecules), so variants are computed the same way.
"""
from __future__ import annotations

import json, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
DFT_DIR = ROOT / "results/v1.1/dft"
BOHR = 0.529177
PARENTS = {
    "triphenylene": "c1ccc2c(c1)c1ccccc1c1ccccc21",
    "TOAT": "O=C1c2cccc3c2N2c4c1cccc4C(=O)c1cccc(C3=O)c12",
    "TOAT-Cl-2Br": "O=C1c2cc(Cl)cc3c2N2c4c1cc(Br)cc4C(=O)c1cc(Br)cc(C3=O)c12",
    "PTCDA": "O=C1OC(=O)c2ccc3c4ccc5C(=O)OC(=O)c6ccc(c7ccc1c2c37)c4c56",
    "H2Pc": "C1=CC=C2C(=C1)C3=NC4=C5C=CC=CC5=C(N4)N=C6C7=CC=CC=C7C(=N6)N=C8C9=CC=CC=C9C(=N8)N=C2N3",
}


# ---------------------------------------------------------------- which DFT file belongs to a SMILES
def _key(smi: str) -> str:
    from hrafm import evaluate as E
    return E.key(E.mol(smi))


def site_variants() -> dict[str, str]:
    """The TOAT-Cl-2Br per-site variants (site A or B varied over H/Cl/Br/CH3/OH, others at reference)."""
    from oracle_toat_dev import GROUPS, SITE_REF, site_smiles
    out = {}
    for site in ("A", "B"):
        for g in GROUPS:
            if g != SITE_REF[site]:
                out[f"TOATsite{site}-{g}"] = site_smiles({**SITE_REF, site: g})
    return out


def find(smi: str, dft_dir: Path = DFT_DIR) -> Path:
    """Path stem (without _charges.json) of the DFT result for this molecule; KeyError if none."""
    k = _key(smi)
    for name, s in {**PARENTS, **site_variants()}.items():
        for d in (dft_dir, dft_dir / "variants"):
            if (d / f"{name}_charges.json").exists() and _key(s) == k:
                return d / name
    raise KeyError(f"no DFT charges for {smi}")


# ---------------------------------------------------------------- load + write ppafm inputs
def load(stem: Path) -> dict:
    """elements, xyz (Å), atom charges, extra-point positions (Å) and charges, from <stem>.xyz/_charges.json."""
    lines = Path(f"{stem}.xyz").read_text().splitlines()
    n = int(lines[0])
    el = [l.split()[0] for l in lines[2:2 + n]]
    xyz = np.array([[float(v) for v in l.split()[1:4]] for l in lines[2:2 + n]])
    c = json.loads(Path(f"{stem}_charges.json").read_text())
    q = np.array(c["charges_esp"], dtype=float)
    ep = np.array(c.get("extra_points_bohr", []), dtype=float).reshape(-1, 3) * BOHR   # older files: no key
    if c["elements"] != el or len(q) != n + len(ep):
        raise ValueError(f"{stem}: atom order / charge count mismatch")
    return {"el": el, "xyz": xyz, "q": q[:n], "ep": ep, "q_ep": q[n:]}


def write_inputs(d: dict, workdir: Path, margin: float = 6.0) -> tuple[Path, Path, tuple[float, float]]:
    """atoms.xyz (atoms + charges, for the LJ field) and elec.xyz (atoms + extra points, for the electrostatic
    field; extra points written as H, the element is not used by the point-charge field). Molecule centred in the
    box at MOL_Z like hrafm.simulate.smiles_to_xyz."""
    from rdkit.Chem import GetPeriodicTable
    from hrafm.simulate import MOL_Z
    pt = GetPeriodicTable()
    xyz, ep = d["xyz"] - d["xyz"].mean(0), d["ep"] - d["xyz"].mean(0)
    a = max(20.0, np.ptp(xyz[:, 0]) + 2 * margin)
    b = max(20.0, np.ptp(xyz[:, 1]) + 2 * margin)
    shift = np.array([a / 2, b / 2, MOL_Z])
    xyz, ep = xyz + shift, ep + shift
    atoms = [f"{pt.GetAtomicNumber(e)} {x:.5f} {y:.5f} {z:.5f} {q:+.4f}" for e, (x, y, z), q in zip(d["el"], xyz, d["q"])]
    extra = [f"1 {x:.5f} {y:.5f} {z:.5f} {q:+.4f}" for (x, y, z), q in zip(ep, d["q_ep"])]
    workdir.mkdir(parents=True, exist_ok=True)
    fa, fe = workdir / "atoms.xyz", workdir / "elec.xyz"
    fa.write_text(f"{len(atoms)}\n\n" + "\n".join(atoms) + "\n")
    fe.write_text(f"{len(atoms) + len(extra)}\n\n" + "\n".join(atoms + extra) + "\n")
    return fa, fe, (a, b)


def simulate(smi: str, workdir: Path, heights, k: float = 0.25, step: float = 0.15) -> dict[float, np.ndarray]:
    """Like hrafm.simulate.simulate_xyz with electrostatics on, but LJ from atoms.xyz and the point-charge
    field from elec.xyz (with extra points)."""
    from hrafm import simulate as S
    fa, fe, box = write_inputs(load(find(smi)), workdir)
    hs, q = sorted(heights), S.TIP_CHARGE
    (workdir / "params.ini").write_text(S.PARAMS_INI.format(
        q=q, k=k, a=box[0], b=box[1], c=20.0, zmin=S.MOL_Z + hs[0], zmax=S.MOL_Z + hs[-1] + 1.0
    ).replace("0.1 0.1 0.1", f"{step} {step} 0.1"))
    steps = [["ppafm-generate-ljff", "-i", fa.name, "-f", "xsf"],
             ["ppafm-generate-elff-point-charges", "-i", fe.name, "--tip", S.TIP_MULTIPOLE, "-f", "xsf"],
             ["ppafm-relaxed-scan", "-k", str(k), "-q", str(q), "-f", "xsf"],
             ["ppafm-plot-results", "-k", str(k), "-q", str(q), "--df", "--save_df", "-f", "xsf"]]
    try:
        for cmd in steps:
            r = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stderr[-800:]}")
        stack, dz = S._load_stack(workdir)
        return {h: stack[min(max(int(round((h - hs[0]) / max(dz, 1e-6))), 0), stack.shape[0] - 1)] for h in hs}
    finally:
        S.cleanup_grids(workdir)


# ---------------------------------------------------------------- DFT recipe (copied from run_dft.py)
def _geom(smi):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smi)); AllChem.EmbedMolecule(m, randomSeed=7); AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    x = m.GetConformer().GetPositions(); x -= x.mean(0)
    u, s, vt = np.linalg.svd(x); x = x @ vt.T; x[:, 2] = 0.0
    return [a.GetSymbol() for a in m.GetAtoms()], x


def _esp_charges(mol, dm, extra=None):
    from pyscf import gto
    from pyscf.data import radii
    pts, rng = [], np.random.default_rng(0)
    for scale in (1.4, 1.6, 1.8, 2.0):
        for i, c in enumerate(mol.atom_coords()):
            r = radii.VDW[gto.charge(mol.atom_symbol(i))] * scale
            v = rng.normal(size=(60, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
            pts.append(c + r * v)
    pts = np.vstack(pts)
    rv = np.array([radii.VDW[gto.charge(mol.atom_symbol(i))] for i in range(mol.natm)])
    d = np.linalg.norm(pts[:, None] - mol.atom_coords()[None], axis=2)
    pts = pts[(d >= 1.39 * rv[None]).all(1)]
    V = np.zeros(len(pts))
    for i0 in range(0, len(pts), 600):
        p = pts[i0:i0 + 600]
        Vn = sum(mol.atom_charge(j) / np.linalg.norm(p - mol.atom_coord(j), axis=1) for j in range(mol.natm))
        V[i0:i0 + 600] = Vn - np.einsum('gij,ij->g', mol.intor('int1e_grids', grids=p), dm)
    sites = mol.atom_coords() if extra is None or len(extra) == 0 else np.vstack([mol.atom_coords(), extra])
    A = 1.0 / np.linalg.norm(pts[:, None] - sites[None], axis=2)
    n = len(sites); M = np.zeros((n + 1, n + 1)); M[:n, :n] = A.T @ A; M[:n, n] = M[n, :n] = 1
    q = np.linalg.solve(M, np.r_[A.T @ V, 0.0])[:n]
    return q, float(np.sqrt(np.mean((A @ q - V) ** 2))), len(pts)


def run_dft(name: str, smi: str, out: Path, threads: int = 2) -> None:
    from pyscf import gto, dft, lib
    lib.num_threads(threads)
    t = time.time(); el, x = _geom(smi)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.xyz").write_text(f"{len(el)}\n{name} planar MMFF (Angstrom)\n" +
                                     "".join(f"{e} {a:.4f} {b:.4f} {c:.4f}\n" for e, (a, b, c) in zip(el, x)))
    mol = gto.M(atom=list(zip(el, x)), basis="def2-svp", unit="Angstrom", verbose=0)
    mf = dft.RKS(mol).density_fit(); mf.xc = "b3lyp"; mf.conv_tol = 1e-7; mf.max_cycle = 100; mf.kernel()
    dm = mf.make_rdm1()
    q0, rms0, npts = _esp_charges(mol, dm)
    xyz, ep, info = mol.atom_coords(), [], []
    for i, e in enumerate(el):
        if e in ("Cl", "Br"):
            j = min((k for k in range(len(el)) if k != i and el[k] == "C"), key=lambda k: np.linalg.norm(xyz[k] - xyz[i]))
            u = (xyz[i] - xyz[j]) / np.linalg.norm(xyz[i] - xyz[j])
            ep.append(xyz[i] + (1.6 if e == "Br" else 1.5) / BOHR * u); info.append({"on_atom": i, "element": e})
    q, rms = (_esp_charges(mol, dm, extra=np.array(ep))[:2]) if ep else (q0, rms0)
    json.dump({"molecule": name, "smiles": smi, "method": "B3LYP/def2-SVP (density fitting), planar MMFF geometry",
               "energy_Ha": mf.e_tot, "converged": bool(mf.converged), "esp_fit_rms_au": rms,
               "esp_fit_rms_atoms_only_au": rms0, "extra_points_bohr": [list(map(float, p)) for p in ep],
               "extra_points": info, "esp_points": npts, "elements": el,
               "charges_esp_atoms_only": [round(float(v), 4) for v in q0],
               "charges_esp": [round(float(v), 4) for v in q], "seconds": round(time.time() - t)},
              open(out / f"{name}_charges.json", "w"), indent=1)
    print(name, "converged", mf.converged, "rms", round(rms, 5), "s", round(time.time() - t), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["variants"]:
        from concurrent.futures import ProcessPoolExecutor
        todo = {n: s for n, s in site_variants().items() if not (DFT_DIR / "variants" / f"{n}_charges.json").exists()}
        with ProcessPoolExecutor(4) as ex:
            for f in [ex.submit(run_dft, n, s, DFT_DIR / "variants") for n, s in todo.items()]:
                f.result()

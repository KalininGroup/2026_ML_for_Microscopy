"""Thin wrapper around ppafm (Probe-Particle Model) to simulate HR-AFM images.

Use it two ways:
1. Hypothesis testing: SMILES guess -> 3-D geometry -> simulated AFM -> compare
   with the experimental crop (this is what the agent does).
2. Training data: simulate many known molecules to train a classifier or an
   image -> structure model (the approach of Alldritt et al., Sci. Adv. 2020).

Settings follow ppafm's own examples/PTCDA_single (tested with ppafm 0.4.1):
molecule centred in a periodic box at z = 10 Å, CO tip (probeType 8, bond 4 Å),
point-charge electrostatics from RDKit Gasteiger charges (config: ELECTROSTATICS, TIP_CHARGE, TIP_MULTIPOLE;
LJ-only with ELECTROSTATICS = False). About 10 s per molecule on CPU.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
import numpy as np

MOL_Z = 10.0  # Å, height of the molecular plane in the box

PARAMS_INI = """\
probeType       8
charge          {q}
klat            {k}
krad            20.0
r0Probe         0.0 0.0 4.0
PBC             True
gridA           {a:.3f} 0.0 0.0
gridB           0.0 {b:.3f} 0.0
gridC           0.0 0.0 {c:.3f}
scanMin         0.0 0.0 {zmin:.2f}
scanMax         {a:.3f} {b:.3f} {zmax:.2f}
scanStep        0.1 0.1 0.1
Amplitude       1.0
"""


def ppafm_available() -> bool:
    return shutil.which("ppafm-generate-ljff") is not None


def smiles_to_xyz(smiles: str, out: Path, margin: float = 6.0) -> tuple[Path, float, float]:
    """Flat 3-D geometry with Gasteiger charges, centred in a box. Returns (path, box_a, box_b)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=0) != 0:
        raise ValueError(f"RDKit could not embed {smiles}")
    AllChem.MMFFOptimizeMolecule(mol)
    AllChem.ComputeGasteigerCharges(mol)
    pos = np.array(mol.GetConformer().GetPositions())
    centred = pos - pos.mean(0)
    _, _, vt = np.linalg.svd(centred)           # rotate so the molecule lies flat
    flat = centred @ vt.T
    a = max(20.0, np.ptp(flat[:, 0]) + 2 * margin)
    b = max(20.0, np.ptp(flat[:, 1]) + 2 * margin)
    flat += np.array([a / 2, b / 2, MOL_Z])
    lines = [str(mol.GetNumAtoms()), ""]
    for atom, (x, y, z) in zip(mol.GetAtoms(), flat):
        q = float(atom.GetProp("_GasteigerCharge"))
        q = 0.0 if not np.isfinite(q) else q
        lines.append(f"{atom.GetAtomicNum()} {x:.5f} {y:.5f} {z:.5f} {q:+.4f}")
    out.write_text("\n".join(lines) + "\n")
    return out, a, b


def _load_stack(workdir: Path) -> tuple[np.ndarray, float]:
    """Return (stack (nz, ny, nx) with z ascending, z step in Å)."""
    from ppafm import io as pio
    f = next(workdir.rglob("df.xsf"), None)
    if f is None:
        raise FileNotFoundError(f"No df.xsf under {workdir}; check ppafm version")
    data, lvec, *_ = pio.load_scal_field(str(f)[:-4], data_format="xsf")
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data[None]
    else:  # ppafm 0.4.x gives (nx, ny, nz) -> (nz, ny, nx)
        data = np.transpose(data, (2, 1, 0))
    dz = float(np.linalg.norm(lvec[3])) / max(data.shape[0] - 1, 1) if data.shape[0] > 1 else 0.1
    return data, dz


def _load_df(workdir: Path) -> np.ndarray:
    """The df slice closest to the molecule, shape (ny, nx)."""
    return _load_stack(workdir)[0][0]


# Electrostatics config. v1.0 default (reproduces all v1.0 results): Gasteiger point charges on the atoms
# (written into the xyz) and a monopole CO tip ("s") with charge -0.05 e. ELECTROSTATICS = False gives LJ-only.
ELECTROSTATICS = True
TIP_CHARGE = -0.05
TIP_MULTIPOLE = "s"      # ppafm tip multipole: s, pz, dz2, ...


def simulate_xyz(xyz: Path, workdir: Path, box: tuple[float, float],
                 q: float | None = None, k: float = 0.25, height: float = 7.2,
                 heights: tuple[float, ...] | None = None, step: float = 0.15,
                 electrostatics: bool | None = None, tip: str | None = None):
    """Run ppafm once. Returns one image at `height`, or {h: image} if `heights` is given.
    Heights = tip pivot height above the molecular plane (Å). All heights come from ONE scan.
    q / electrostatics / tip default to the module config (TIP_CHARGE, ELECTROSTATICS, TIP_MULTIPOLE);
    electrostatics False (or q = 0) = Lennard-Jones only."""
    if not ppafm_available():
        raise RuntimeError("ppafm not installed: pip install ppafm")
    es = ELECTROSTATICS if electrostatics is None else electrostatics
    q = (TIP_CHARGE if q is None else q) if es else 0.0
    tip = tip or TIP_MULTIPOLE
    hs = sorted(heights) if heights else [height]
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(xyz, workdir / "input.xyz")
    (workdir / "params.ini").write_text(PARAMS_INI.format(
        q=q, k=k, a=box[0], b=box[1], c=20.0,
        zmin=MOL_Z + hs[0], zmax=MOL_Z + hs[-1] + 1.0).replace("0.1 0.1 0.1", f"{step} {step} 0.1"))
    steps = [["ppafm-generate-ljff", "-i", "input.xyz", "-f", "xsf"]]
    if q != 0:
        steps.append(["ppafm-generate-elff-point-charges", "-i", "input.xyz", "--tip", tip, "-f", "xsf"])
    steps += [["ppafm-relaxed-scan", "-k", str(k), "-q", str(q), "-f", "xsf"],
              ["ppafm-plot-results", "-k", str(k), "-q", str(q), "--df", "--save_df", "-f", "xsf"]]
    for cmd in steps:
        r = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stderr[-800:]}")
    stack, dz = _load_stack(workdir)
    out = {}
    for h in hs:
        i = int(round((h - hs[0]) / max(dz, 1e-6)))
        out[h] = stack[min(max(i, 0), stack.shape[0] - 1)]
    return out if heights else out[hs[0]]


KEEP_GRIDS = False  # set True (run_eval --keep-grids) to keep ppafm's force-field / df grids on disk
GRID_SUFFIXES = (".xsf", ".npy")


def cleanup_grids(workdir: Path) -> int:
    """Delete ppafm grid files (*.xsf, *.npy, often GBs per candidate) under workdir; keep df_*.png,
    params, geometry. Returns bytes freed."""
    freed = 0
    for f in Path(workdir).rglob("*"):
        if f.is_file() and f.suffix in GRID_SUFFIXES:
            freed += f.stat().st_size
            f.unlink()
    return freed


def simulate_smiles(smiles: str, workdir: Path, keep_grids: bool | None = None, **kw) -> np.ndarray:
    """Images are loaded into memory before the grids are removed (unless keep_grids / KEEP_GRIDS)."""
    workdir.mkdir(parents=True, exist_ok=True)
    xyz, a, b = smiles_to_xyz(smiles, workdir / "guess.xyz")
    try:
        return simulate_xyz(xyz, workdir / "ppafm", (a, b), **kw)
    finally:
        if not (KEEP_GRIDS if keep_grids is None else keep_grids):
            cleanup_grids(workdir / "ppafm")

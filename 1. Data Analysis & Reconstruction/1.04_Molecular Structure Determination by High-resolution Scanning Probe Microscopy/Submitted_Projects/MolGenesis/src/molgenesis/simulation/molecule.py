from ._env import configure_runtime_env
configure_runtime_env()

from dataclasses import dataclass
from typing import List
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .config import SimulationConfig

# Reference radii in angstroms from PPAFM 0.4.1 defaults/atomtypes.ini.
RADII = {"H": 1.4870, "C": 1.9080, "N": 1.7800, "O": 1.6612,
         "F": 1.7500, "S": 2.0000, "Cl": 1.9480, "Br": 2.2200}


def lj_reference_height(coords, symbols):
    """Carbon-equivalent height of the upper Lennard-Jones envelope."""
    return max(z + RADII[s] for z, s in zip(coords[:, 2], symbols)) - RADII["C"]


@dataclass
class AdsorbedMolecule:
    smiles: str
    symbols: List[str]
    coords: np.ndarray
    charges: np.ndarray

    def to_xyz_string(self) -> str:
        lines = [str(len(self.symbols)), f"SMILES: {self.smiles} (x, y, z, q_MMFF94)"]
        for sym, (x, y, z), q in zip(self.symbols, self.coords, self.charges):
            lines.append(f"{sym:<2s} {x:10.4f} {y:10.4f} {z:10.4f} {q:10.5f}")
        return "\n".join(lines) + "\n"


def build_adsorbed_molecule(smiles: str, cfg: SimulationConfig, seed: int = 42) -> AdsorbedMolecule:
    """Embed 3D conformer, optimize with MMFF94, flatten onto substrate, and apply random orientation/tilt."""
    rng = np.random.default_rng(seed)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        params.useRandomCoords = True
        params.maxAttempts = 250
        status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        AllChem.Compute2DCoords(mol)

    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=800)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=800)

    mmff_props = AllChem.MMFFGetMoleculeProperties(mol)
    if mmff_props is None:
        AllChem.ComputeGasteigerCharges(mol)

    conf = mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=np.float64)
    coords -= coords.mean(axis=0)

    _, _, vt = np.linalg.svd(coords)
    coords = coords @ vt.T
    coords[:, 2] *= cfg.z_flatten_factor

    if cfg.random_xy_rotation:
        phi = rng.uniform(0.0, 2.0 * np.pi)
        rot_z = np.array([
            [np.cos(phi), -np.sin(phi), 0.0],
            [np.sin(phi),  np.cos(phi), 0.0],
            [0.0, 0.0, 1.0],
        ])
        coords = coords @ rot_z.T

    if cfg.max_tilt_deg > 0.0:
        theta = np.deg2rad(rng.uniform(0.0, cfg.max_tilt_deg))
        psi = rng.uniform(0.0, 2.0 * np.pi)
        axis = np.array([np.cos(psi), np.sin(psi), 0.0])
        k_mat = np.array([
            [0.0, 0.0, axis[1]],
            [0.0, 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ])
        rot_tilt = np.eye(3) + np.sin(theta) * k_mat + (1.0 - np.cos(theta)) * (k_mat @ k_mat)
        coords = coords @ rot_tilt.T

    if cfg.z_anchor == "top":
        coords[:, 2] -= coords[:, 2].max()
    elif cfg.z_anchor == "lj_envelope":
        coords[:, 2] -= lj_reference_height(coords, [a.GetSymbol() for a in mol.GetAtoms()])
    elif cfg.z_anchor != "center":
        raise ValueError(f"Unsupported z_anchor: {cfg.z_anchor!r}")

    symbols: List[str] = []
    charges: List[float] = []
    for idx, atom in enumerate(mol.GetAtoms()):
        q = float(mmff_props.GetMMFFPartialCharge(idx)) if mmff_props else float(atom.GetProp("_GasteigerCharge"))
        if np.isnan(q) or np.isinf(q):
            q = 0.0
        symbols.append(atom.GetSymbol())
        charges.append(q)

    return AdsorbedMolecule(
        smiles=smiles,
        symbols=symbols,
        coords=coords.astype(np.float32),
        charges=np.array(charges, dtype=np.float32),
    )

"""Matched single-substitution series for the CO HR-AFM pilot."""
from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors, rdMolTransforms
from scipy.spatial.transform import Rotation

from .config import SimulationConfig
from .molecule import AdsorbedMolecule, lj_reference_height

CORES = {
    "naphthalene": "c1ccc2ccccc2c1",
    "pentacene": "c1ccc2cc3cc4cc5ccccc5cc4cc3cc2c1",
    "tetracene": "c1ccc2cc3cc4ccccc4cc3cc2c1",
    "pyrene": "c1cc2ccc3cccc4ccc(c1)c2c34",
    "perylene": "c1-4cccc2cccc(c21)-c5cccc6cccc4c65",
    "phenanthrene": "c1ccc2c(c1)ccc3ccccc23",
    "fluorene": "c1ccc2c(c1)Cc1ccccc1-2",
    "biphenyl": "c1ccccc1-c1ccccc1",
}
GROUPS = {"H": None, "OH": "O", "NH2": "N", "CH3": "C", "CH2CH3": "CC",
          "COOH": "C(=O)O", "OCH3": "OC", "CHO": "C=O"}


def pilot_config():
    return SimulationConfig(
        grid_a=(24., 0., 0.), grid_b=(0., 24., 0.), grid_c=(0., 0., 12.),
        grid_origin=(-12., -12., -4.), periodic=False,
        scan_min=(-10.16, -10.16, 6.8), scan_max=(10.16, 10.16, 8.3),
        scan_step=(0.16, 0.16, 0.1), scan_z_reference="closest",
        amplitude=1.2, z_anchor="lj_envelope", z_flatten_factor=1.,
        random_xy_rotation=False, max_tilt_deg=0.,
        psf_sigma_px=0., row_flicker_ratio=0., detector_noise_ratio=0.,
    )


@dataclass(frozen=True)
class Case:
    core: str
    group: str = "H"
    site: int = 1  # zero-based core atom index, retained in the SDF
    variant: str = "base"
    tilt_deg: float = 0.
    seed: int = 42

    @property
    def mol_id(self):
        return f"{self.core}_{self.group}" + (f"_i{self.site}" if self.group != "H" else "")

    @property
    def sample_id(self):
        return f"{self.mol_id}_{self.variant}"


def pilot_cases():
    return [
        *(Case(name) for name in CORES),
        *(Case("naphthalene", group) for group in GROUPS if group != "H"),
        Case("naphthalene", "OH", site=2),
        Case("naphthalene", "OH", variant="rotamer"),
        Case("naphthalene", "OH", variant="tilt", tilt_deg=8.),
        Case("pyrene", "OH"), Case("pyrene", "COOH"),
    ]


def _pose(coords, symbols, n_core, tilt_deg):
    # Fit the scaffold alone so that a substituent cannot set the scan axes.
    center = coords[:n_core].mean(axis=0)
    core = coords[:n_core] - center
    _, _, axes = np.linalg.svd(core, full_matrices=False)
    for axis in axes[:2]:
        projection = core @ axis
        if projection[np.flatnonzero(abs(projection) > 0.4)[0]] < 0:
            axis *= -1
    axes[2] = np.cross(axes[0], axes[1])
    rotation = Rotation.from_euler("y", tilt_deg, degrees=True).as_matrix() @ axes
    xyz = (coords - center) @ rotation.T
    z_top = lj_reference_height(xyz, symbols)
    xyz[:, 2] -= z_top
    return xyz.round(4), {
        "rotation_matrix": rotation.tolist(),
        "translation_A": (-rotation @ center - [0., 0., z_top]).tolist(),
        "tilt_y_deg": tilt_deg,
        "alignment": "Core principal axes, right-handed. xyz_scan = xyz_MMFF @ R.T + translation",
    }


def prepare_case(case: Case):
    """Build the explicit-H graph and the exact coordinates passed to PPAFM."""
    mol = Chem.MolFromSmiles(CORES[case.core])
    n_core = mol.GetNumAtoms()
    if mol.GetAtomWithIdx(case.site).GetTotalNumHs() != 1:
        raise ValueError(f"Expected an aromatic CH at {case.site}")
    fragment = GROUPS[case.group]
    if fragment:
        editable = Chem.RWMol(Chem.CombineMols(mol, Chem.MolFromSmiles(fragment)))
        editable.AddBond(case.site, n_core, Chem.BondType.SINGLE)
        mol = editable.GetMol()
        Chem.SanitizeMol(mol)
    smiles = Chem.MolToSmiles(mol)
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = case.seed
    if AllChem.EmbedMolecule(mol, params) != 0 or not AllChem.MMFFHasAllMoleculeParams(mol):
        raise ValueError(f"Failed to prepare {case.sample_id} for MMFF94")
    conf = mol.GetConformer()
    torsion = None
    if case.core == "naphthalene" and case.group == "OH" and case.site == 1:
        hydrogen = next(a.GetIdx() for a in mol.GetAtomWithIdx(n_core).GetNeighbors()
                        if a.GetAtomicNum() == 1)
        torsion = [0, case.site, n_core, hydrogen]
        rdMolTransforms.SetDihedralDeg(conf, *torsion, 180. if case.variant == "rotamer" else 0.)
    if AllChem.MMFFOptimizeMolecule(mol, maxIters=1000) != 0:
        raise ValueError(f"MMFF94 did not converge for {case.sample_id}")
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    xyz, pose = _pose(conf.GetPositions(), symbols, n_core, case.tilt_deg)
    for i, point in enumerate(xyz):
        conf.SetAtomPosition(i, point)
    if torsion:
        pose["dihedral_indices"] = torsion
        pose["dihedral_deg"] = rdMolTransforms.GetDihedralDeg(conf, *torsion)
    props = AllChem.MMFFGetMoleculeProperties(mol)
    charges = np.array([props.GetMMFFPartialCharge(i) for i in range(len(symbols))]).round(5)
    group_indices = list(range(n_core, mol.GetNumHeavyAtoms()))
    parents = group_indices.copy() if fragment else [case.site]
    group_indices.extend(a.GetIdx() for i in parents
                         for a in mol.GetAtomWithIdx(i).GetNeighbors() if a.GetAtomicNum() == 1)
    meta = {
        "sample_id": case.sample_id, "mol_id": case.mol_id, "variant": case.variant,
        "core": case.core, "group": case.group, "attachment_index": case.site,
        "group_indices": group_indices, "core_smiles": CORES[case.core],
        "smiles": smiles, "formula": rdMolDescriptors.CalcMolFormula(mol),
        "symbols": symbols, "coords_A": xyz.tolist(), "charges_mmff94_e": charges.tolist(),
        "pose": pose, "seed": case.seed,
    }
    mol.SetProp("_Name", case.sample_id)
    for key in ("mol_id", "smiles", "formula", "core", "group", "attachment_index"):
        mol.SetProp(key, str(meta[key]))
    return mol, AdsorbedMolecule(smiles, symbols, xyz, charges), meta

"""Matched polycycles, mixed aromatic/aliphatic systems and chain controls."""
import csv
import random
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors, rdMolTransforms
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .molecule import AdsorbedMolecule, lj_reference_height
from .pilot import CORES, GROUPS, pilot_config

# Group labels refer to the attached fragment. Core heteroatoms remain in core_smiles.
FRAGMENTS = {**GROUPS, "Cl": "Cl", "Br": "Br", "CN": "C#N", "NO2": "[N+](=O)[O-]",
             "F": "F", "CF3": "C(F)(F)F", "CHF2": "C(F)F", "OCF3": "OC(F)(F)F",
             "SH": "S", "SCH3": "SC", "SO2CH3": "S(=O)(=O)C", "SO3H": "S(=O)(=O)O",
             "imidazolyl": "c1cnc[nH]1"}
SCAFFOLDS = {
    "fused": {
        "coronene": "c1cc2ccc3ccc4ccc5ccc6ccc1c7c2c3c4c5c67",
        "chrysene": "c1ccc2c(c1)ccc3c2ccc4ccccc34",
        "triphenylene": "c1ccc2c(c1)c3ccccc3c4ccccc24",
        "picene": "c1ccc2c(c1)ccc1c2ccc2c1ccc1ccccc12",
        "fluoranthene": "c1cccc-2c1-c3cccc4cccc2c34",
        "benzopyrene": "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34",
        "indenofluorene": "c1ccc2c(c1)Cc1cc3c(cc1-2)Cc1ccccc1-3",
    },
    "heterocyclic": {
        "indolocarbazole": "c1ccc2c(c1)[nH]c3cc4c(cc23)[nH]c5ccccc45",
        "quinacridone": "O=c1c2ccccc2[nH]c2cc3c(=O)c4ccccc4[nH]c3cc12",
        "diazapyrene": "c1nc2ccc3cncc4ccc(c1)c2c34",
        "perylene_diimide": "C1=CC2=C3C(=CC=C4C3=C1C5=C6C4=CC=C7C6=C(C=C5)C(=O)NC7=O)C(=O)NC2=O",
    },
    "partially_saturated": {
        "tetrahydrochrysene": "C1CCCc2c1ccc1c2ccc2ccccc12",
        "tetrahydrotriphenylene": "C1CCCc2c1c1ccccc1c1ccccc21",
        "dihydropyrene": "C1Cc2ccc3cccc4ccc(c1)c2c34",
        "cyclopentaphenanthrene": "C1CCc2c1ccc1c2ccc2ccccc12",
    },
    "linked": {
        "binaphthyl": "c1ccc2ccccc2c1-c1ccc2ccccc2c1",
        "phenylpyrene": "c1(-c5ccccc5)cc2ccc3cccc4ccc(c1)c2c34",
        "diaryl": "c1ccc2cc(-c3ccc4c(c3)Cc3ccccc3-4)ccc2c1",
        "three_arm": "c1(-c2ccccc2)cc(-c2ccc3ccccc3c2)cc(-c2ccccc2)c1",
        "ethylene_bridge": "c1ccc2cc(CCc3ccc4ccccc4c3)ccc2c1",
    },
    "chain": {"C12": "C" * 12, "C14": "C" * 14},
}


def batch_config(compact=False):
    cfg = replace(pilot_config(), grid_a=(26., 0., 0.), grid_b=(0., 26., 0.),
                   grid_origin=(-13., -13., -5.), scan_step=(.18, .18, .1),
                   scan_min=(-11.43, -11.43, 6.8), scan_max=(11.43, 11.43, 8.3),
                   psf_sigma_px=.65, row_flicker_ratio=.012, detector_noise_ratio=.018)
    if compact:
        # Isolated probe positions span roughly 2.8 to 5.7 A. Keep the 0.1 A field step.
        return replace(cfg, grid_origin=(-13., -13., 1.), grid_c=(0., 0., 6.))
    return cfg


@dataclass(frozen=True)
class Design:
    family: str
    core: str
    smiles: str
    groups: tuple
    seed: int
    angle: float
    tilt: float
    reference: str = ""

    @property
    def sample_id(self):
        return self.reference or self.core + "_" + "_".join(f"{name}_i{i}" for i, name in self.groups)

    @property
    def mol_id(self):
        return self.sample_id


@dataclass(frozen=True)
class Comparison(Design):
    variant: str = "base"
    klat: float = .34
    amplitude_pm: int = 60
    torsion_deg: int | None = None

    @property
    def mol_id(self):
        return super().sample_id

    @property
    def sample_id(self):
        return self.mol_id + "_" + self.variant


def matched_series():
    # Each pair represents different symmetry classes. Avoid the pilot's pyrene site 1.
    sites = {"pentacene": (0, 6), "pyrene": (0, 3), "perylene": (2, 1), "tetracene": (0, 4)}
    cases = []
    for core, (a, b) in sites.items():
        s = CORES[core]
        graph = Chem.MolFromSmiles(s)
        distances = Chem.GetDistanceMatrix(graph)[a]
        far = max((i for i in range(len(distances)) if graph.GetAtomWithIdx(i).GetTotalNumHs()),
                  key=lambda i: distances[i])
        first = {}
        for site in (a, b):
            for group in ("OH", "NH2", "CH3", "CH2CH3", "COOH", "OCH3", "CHO"):
                torsion = 0 if site == a and group in ("OH", "OCH3") else None
                case = Comparison("matched", core, s, ((site, group),), 42000 + len(cases),
                                  0., 0., torsion_deg=torsion)
                cases.append(case)
                if site == a:
                    first[group] = case
        for left, right in (("OH", "COOH"), ("NH2", "CHO"), ("CH3", "OCH3")):
            cases.append(Comparison("matched", core, s, ((a, left), (far, right)),
                                    42000 + len(cases), 0., 0.))
        cases.extend(replace(first[g], variant="rotamer", torsion_deg=180) for g in ("OH", "OCH3"))
        cases.extend(replace(first["CH2CH3"], variant=f"tilt{t:+d}", tilt=t) for t in (-6, 6))
        cases.extend(replace(first["COOH"], variant=f"k{k:.2f}", klat=k) for k in (.25, .50))
        cases.extend(replace(first["COOH"], variant=f"A{amp}", amplitude_pm=amp) for amp in (50, 70))
    return cases


def perylene_series():
    """Keep the perylene scaffold fixed. Use inequivalent sites 2 and 11 for the matrix."""
    groups = ("OH", "NH2", "CH3", "CH2CH3", "COOH", "OCH3", "CHO")
    cases = []

    def add(attachments, torsion=None):
        case = Comparison("perylene_series", "perylene", CORES["perylene"], attachments,
                          43000 + len(cases), 0., 0., torsion_deg=torsion)
        cases.append(case)
        return case

    for group in groups:
        add(((3, group),))
    pairs = {}
    for left in groups:
        for right in groups:
            rotate = left in ("OH", "OCH3") and right in ("NH2", "CH3", "COOH", "CHO")
            pairs[left, right] = add(((2, left), (11, right)), 0 if rotate else None)
    for left in ("OH", "NH2", "COOH", "OCH3"):
        for right in ("CHO", "CH3", "CH2CH3"):
            add(((2, left), (11, right), (16, "COOH" if left != "COOH" else "OH")))
    for case in pairs.values():
        if case.torsion_deg is not None:
            cases.append(replace(case, variant="rotamer", torsion_deg=180))
    for group in ("OH", "NH2", "COOH", "OCH3"):
        case = pairs["CH2CH3", group]
        cases.extend(replace(case, variant=f"tilt{t:+d}", tilt=t) for t in (-6, 6))
        control = pairs[group, "CHO"]
        cases.extend(replace(control, variant=f"k{k:.2f}", klat=k) for k in (.25, .50))
        cases.extend(replace(control, variant=f"A{amp}", amplitude_pm=amp) for amp in (50, 70))
    return cases


def scan_config(case, pixels=128):
    cfg = batch_config(compact=isinstance(case, Comparison))
    if isinstance(case, Comparison):
        cfg = replace(cfg, klat=case.klat, amplitude=case.amplitude_pm / 50.)
    if pixels == 128:
        return cfg
    half = round((pixels - 1) * cfg.scan_step[0] / 2, 6)
    edge = float(np.ceil(half + 1.5))
    return replace(cfg, scan_min=(-half, -half, cfg.scan_min[2]),
                   scan_max=(half, half, cfg.scan_max[2]), grid_origin=(-edge, -edge, cfg.grid_origin[2]),
                   grid_a=(2*edge, 0., 0.), grid_b=(0., 2*edge, 0.))


def required_pixels(coords):
    """Keep 1.33 A or more between the outermost atom and the last pixel center."""
    half = np.abs(coords[:, :2]).max() + 1.33
    return max(128, int(np.ceil((2 * half / .18 + 1) / 16)) * 16)


def designs(known_csv: Path, batch=1):
    if batch < 1:
        raise ValueError("Batch numbering starts at 1")
    if batch == 2:
        return matched_series()
    if batch == 3:
        return perylene_series()
    with known_csv.open(encoding="utf-8") as f:
        refs = {r["id"]: r["smiles"] for r in csv.DictReader(f)}
    names = {Chem.MolToSmiles(Chem.MolFromSmiles(s)): name for name, s in refs.items()}
    library = {"reference_series": {k: refs[k] for k in ("TOAT", "H2Pc", "PTCDA")}, **SCAFFOLDS}
    rng = np.random.default_rng(20261216)
    result = []
    for family, cores in library.items():
        for core, smiles in cores.items():
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(core)
            sites = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C"
                     and a.GetIsAromatic() and a.GetTotalNumHs() == 1]
            j = len(result) // 4
            angle = float(rng.uniform(0, 360))
            if family == "chain":
                a, b = 0, mol.GetNumAtoms() - 1
                variants = [((a, "H"),), ((a, "COOH"),), ((a, "OH"), (b, "COOH")),
                            ((a, "COOH"), (b, "imidazolyl"))]
                angle = 40.
            else:
                a = sites[j % len(sites)]
                matrix = Chem.GetDistanceMatrix(mol)
                distances = matrix[a]
                b = max(sites, key=lambda i: distances[i])
                c = max(sites, key=lambda i: min(distances[i], matrix[b, i]))
                first = ("OH", "NH2", "CH3", "COOH", "CHO")[j % 5]
                second = ("CH3", "COOH", "OH", "NH2", "OCH3")[j % 5]
                third = ("OH", "CH3", "COOH", "NH2", "CHO", "CN", "CH2CH3", "NO2")[j % 8]
                variants = [((a, "H"),), ((a, first),), ((a, second),),
                            ((b, third), (c, first))]
                if core == "TOAT":
                    variants[-1] = ((5, "Cl"), (12, "Br"), (19, "Br"))
            for k, groups in enumerate(variants):
                case = Design(family, core, smiles, groups, 31000 + len(result),
                              angle, (0., 0., 0., 2.5)[k])
                graph, _ = build_graph(case)
                ref = names.get(Chem.MolToSmiles(graph), "")
                result.append(replace(case, reference=ref))
    if batch == 1:
        return result
    return _next_designs(result, batch)


def _next_designs(initial, batch):
    """Reserve earlier graphs even when later batches run on another machine."""
    seen = {Chem.MolToSmiles(build_graph(c)[0]) for c in initial}
    out = []
    for j, parent in enumerate(initial[::4]):
        mol = Chem.MolFromSmiles(parent.smiles)
        rng = random.Random(7400 + j)
        if parent.family == "chain":
            ends = ("OH", "NH2", "COOH", "CHO", "CN", "imidazolyl", "OCH3")
            options = [((0, a), (mol.GetNumAtoms() - 1, b))
                       for a, b in combinations_with_replacement(ends, 2)]
        else:
            sites = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C"
                     and a.GetIsAromatic() and a.GetTotalNumHs() == 1]
            pairs = [("OH", "CH3"), ("COOH", "OH"), ("NH2", "CH3"), ("OH", "OH"),
                     ("CHO", "NH2"), ("OCH3", "OH"), ("CN", "CH3"), ("COOH", "NH2")]
            options = [((i, a), (k, b)) for i, k in combinations(sites, 2) for a, b in pairs]
        rng.shuffle(options)
        count = 0
        for groups in options:
            candidate = replace(parent, reference="", groups=groups,
                                seed=parent.seed + 100 * (1 + count // 4) + count % 4,
                                tilt=(0., -1., 1., 2.)[count % 4])
            smi = Chem.MolToSmiles(build_graph(candidate)[0])
            if smi in seen:
                continue
            seen.add(smi)
            if count >= 4 * (batch - 2):
                out.append(candidate)
            count += 1
            if count == 4 * (batch - 1):
                break
        else:
            raise ValueError(f"Exhausted unique variants for {parent.core} before batch {batch}")
    return out


def build_graph(case):
    graph = Chem.MolFromSmiles(case.smiles)
    attachments = []
    for site, name in case.groups:
        start = graph.GetNumAtoms()
        if name != "H":
            frag = Chem.MolFromSmiles(FRAGMENTS[name])
            edit = Chem.RWMol(Chem.CombineMols(graph, frag))
            edit.AddBond(site, start, Chem.BondType.SINGLE)
            graph = edit.GetMol()
            Chem.SanitizeMol(graph)
        attachments.append({"group": name, "attachment_index": site,
                            "group_indices": list(range(start, graph.GetNumAtoms()))})
    return graph, attachments


def _surface_pose(mol, n_core):
    """Bias a subset of heavy atoms toward a plane during MMFF relaxation."""
    ff = AllChem.MMFFGetMoleculeForceField(mol, AllChem.MMFFGetMoleculeProperties(mol))
    k = 6.0  # kcal/mol/A^2

    def objective(x):
        z = x[2:3*n_core:3]
        energy = ff.CalcEnergy(x) + .5 * k * (z @ z)
        grad = np.array(ff.CalcGrad(x))
        grad[2:3*n_core:3] += k * z
        return energy, grad

    result = minimize(objective, mol.GetConformer().GetPositions().ravel(), jac=True,
                      method="L-BFGS-B", options={"maxiter": 1500})
    if not result.success:
        raise ValueError(result.message)
    return result.x.reshape(-1, 3)


def _embed(mol, case, n_core):
    params = AllChem.ETKDGv3()
    params.randomSeed = case.seed
    params.numThreads = 1
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise ValueError(f"No MMFF94 parameters for {case.sample_id}")
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=5 if case.family == "linked" else 1, params=params)
    if not ids:
        params.useRandomCoords = True
        ids = AllChem.EmbedMultipleConfs(mol, numConfs=1, params=params)
    candidates = []
    for cid in ids:
        conf = mol.GetConformer(cid)
        if isinstance(case, Comparison) and case.torsion_deg is not None:
            rdMolTransforms.SetDihedralDeg(conf, *_torsion(mol, case, n_core), case.torsion_deg)
        if case.family == "chain":
            for i in range(n_core - 3):
                rdMolTransforms.SetDihedralDeg(conf, i, i+1, i+2, i+3, 180.)
        if AllChem.MMFFOptimizeMolecule(mol, confId=cid, maxIters=1500):
            continue
        coords = conf.GetPositions()
        centered = coords[:n_core] - coords[:n_core].mean(0)
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        # For a zigzag chain use the carbon backbone to define the plane.
        axes[2] = np.cross(axes[0], axes[1])
        candidates.append((np.ptp(centered @ axes[2]), cid, axes))
    if not candidates:
        raise ValueError(f"No converged conformer for {case.sample_id}")
    _, cid, axes = min(candidates, key=lambda x: x[0])
    conf = Chem.Conformer(mol.GetConformer(cid))
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    xyz = mol.GetConformer().GetPositions()
    if case.family in ("linked", "chain"):
        for i, p in enumerate((xyz - xyz[:n_core].mean(0)) @ axes.T):
            mol.GetConformer().SetAtomPosition(i, p)
        count = mol.GetNumHeavyAtoms() if case.family == "chain" else n_core
        xyz = _surface_pose(mol, count)
        _, _, axes = np.linalg.svd(xyz[:count] - xyz[:count].mean(0), full_matrices=False)
    return axes, xyz


def _torsion(mol, case, n_core):
    site = case.groups[0][0]
    adjacent = min(a.GetIdx() for a in mol.GetAtomWithIdx(site).GetNeighbors() if a.GetIdx() < n_core)
    terminal = next(a.GetIdx() for a in mol.GetAtomWithIdx(n_core).GetNeighbors() if a.GetIdx() != site)
    return [adjacent, site, n_core, terminal]


@lru_cache(maxsize=64)
def _reference_xy(smiles):
    # Keep one atom-indexed orientation even for nearly circular cores.
    core = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(core)
    xy = core.GetConformer().GetPositions()[:, :2]
    return xy - xy.mean(0)


def _register_core(axes, coords, smiles):
    """Resolve in-plane rotation and face against a common scaffold template."""
    xy = (coords - coords.mean(0)) @ axes[:2].T
    u, _, vt = np.linalg.svd(xy.T @ _reference_xy(smiles))
    a, b = (u @ vt).T @ axes[:2]
    # Preserve 3D chirality even when the planar alignment switches faces.
    return np.array([a, b, np.cross(a, b)])


def prepare(case):
    graph, attachments = build_graph(case)
    smiles = Chem.MolToSmiles(graph)
    n_core = Chem.MolFromSmiles(case.smiles).GetNumAtoms()
    mol = Chem.AddHs(graph)
    axes, coords = _embed(mol, case, n_core)
    conf = mol.GetConformer()
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    for vec in axes[:2]:
        projection = (coords[:n_core] - coords[:n_core].mean(0)) @ vec
        if projection[np.argmax(abs(projection) > .25)] < 0:
            vec *= -1
    axes[2] = np.cross(axes[0], axes[1])
    if case.family == "site":
        axes = _register_core(axes, coords[:n_core], case.smiles)
    rot = Rotation.from_euler("yz", [case.tilt, case.angle], degrees=True).as_matrix() @ axes
    xyz = coords @ rot.T
    shift = -xyz[:n_core].mean(0) if isinstance(case, Comparison) else -(xyz.max(0) + xyz.min(0)) / 2
    shift[2] = -lj_reference_height(xyz, symbols)
    xyz = (xyz + shift).round(4)
    if xyz[:, 2].min() < -4.8:
        raise ValueError(f"Outside padded grid {case.sample_id}: {xyz.min(0)}, {xyz.max(0)}")
    for i, point in enumerate(xyz):
        conf.SetAtomPosition(i, point)
    for group in attachments:
        indices = group["group_indices"]
        parents = indices.copy() or [group["attachment_index"]]
        indices.extend(a.GetIdx() for i in parents for a in mol.GetAtomWithIdx(i).GetNeighbors()
                       if a.GetAtomicNum() == 1)
    props = AllChem.MMFFGetMoleculeProperties(mol)
    charges = np.array([props.GetMMFFPartialCharge(i) for i in range(len(symbols))]).round(5)
    Chem.SanitizeMol(mol)
    rings = [list(r) for r in mol.GetRingInfo().AtomRings()]
    meta = dict(sample_id=case.sample_id, mol_id=case.mol_id, core=case.core, family=case.family,
                reference=case.reference, seed=case.seed, smiles=smiles, core_smiles=case.smiles,
                formula=rdMolDescriptors.CalcMolFormula(mol), symbols=symbols, coords_A=xyz.tolist(),
                charges_mmff94_e=charges.tolist(), attachments=attachments,
                group="+".join(g["group"] for g in attachments),
                ring_indices=rings, ring_centers_A=[xyz[r].mean(0).tolist() for r in rings],
                ring_count=len(rings), relief_A=round(float(np.ptp(xyz[:, 2])), 4),
                core_plane_k_kcal_mol_A2=6.0 if case.family in ("linked", "chain") else 0.,
                pose=dict(rotation_matrix=rot.tolist(), translation_A=shift.tolist(),
                          tilt_y_deg=case.tilt, azimuth_z_deg=case.angle))
    if isinstance(case, Comparison):
        meta.update(variant=case.variant, klat_N_m=case.klat, amplitude_pm=case.amplitude_pm)
        if case.torsion_deg is not None:
            ids = _torsion(mol, case, n_core)
            meta["pose"].update(dihedral_indices=ids, dihedral_deg=rdMolTransforms.GetDihedralDeg(conf, *ids))
    mol.SetProp("_Name", case.sample_id)
    for key in ("mol_id", "smiles", "formula", "core", "group", "family"):
        mol.SetProp(key, meta[key])
    return mol, AdsorbedMolecule(smiles, symbols, xyz, charges), meta

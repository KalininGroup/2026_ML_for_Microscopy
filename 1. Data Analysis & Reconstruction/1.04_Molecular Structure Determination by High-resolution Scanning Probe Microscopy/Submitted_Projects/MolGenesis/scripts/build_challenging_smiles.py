import argparse
import csv
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from molgenesis._env import configure_runtime_env

configure_runtime_env()

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# Nucleos policiclicos aromaticos, heteroaromaticos y 3D no planos
CORES: Dict[str, str] = {
    "anthracene": "c1ccc2cc3ccccc3cc2c1",
    "phenanthrene": "c1ccc2c(c1)ccc3ccccc23",
    "pyrene": "c1cc2ccc3cccc4ccc(c1)c2c34",
    "triphenylene": "c1ccc2c(c1)c3ccccc3c4ccccc24",
    "chrysene": "c1ccc2c(c1)ccc3c2ccc4ccccc34",
    "tetracene": "c1ccc2cc3cc4ccccc4cc3cc2c1",
    "perylene": "c1-4cccc2cccc(c21)-c5cccc6cccc4c65",
    "fluoranthene": "c1cccc-2c1-c3cccc4cccc2c34",
    "helicene4": "c1ccc2c(c1)ccc3ccc4ccccc4c23",
    "helicene5": "c1ccc2c(c1)ccc3ccc4ccc5ccccc5c4c23",
    "coronene": "c1cc2ccc3ccc4ccc5ccc6ccc1c7c2c3c4c5c67",
    "toat": "N(c1c(O2)cccc1O3)(c1c2cccc1O4)c1c3cccc14",
    "carbazole": "c1ccc2c(c1)[nH]c3ccccc23",
    "dibenzofuran": "c1ccc2c(c1)oc3ccccc23",
    "dibenzothiophene": "c1ccc2c(c1)sc3ccccc23",
    "acridine": "c1ccc2nc3ccccc3cc2c1",
    "phenazine": "c1ccc2nc3ccccc3nc2c1",
    "phenanthroline": "c1cnc2c(c1)ccc3cccnc23",
    "anthraquinone": "O=C1c2ccccc2C(=O)c3ccccc13",
    "quinacridone": "O=c1c2ccccc2[nH]c3cc4c(=O)c5ccccc5[nH]c4cc13",
    "btbt": "c1ccc2c(c1)sc3c2sc4ccccc34",
    "indolocarbazole": "c1ccc2c(c1)[nH]c3cc4c(cc23)[nH]c5ccccc45",
    "ntcda": "O=C1OC(=O)c2ccc3C(=O)OC(=O)c4ccc1c2c34",
    "ptcda": "C1=CC2=C3C(=CC=C4C3=C1C5=C6C4=CC=C7C6=C(C=C5)C(=O)OC7=O)C(=O)OC2=O",
    "pdi": "C1=CC2=C3C(=CC=C4C3=C1C5=C6C4=CC=C7C6=C(C=C5)C(=O)NC7=O)C(=O)NC2=O",
    "binaphthyl": "c1ccc2ccccc2c1-c3cccc4ccccc34",
    "dibenzodioxin": "c1ccc2c(c1)Oc3ccccc3O2",
    "phenothiazine": "c1ccc2c(c1)Nc3ccccc3S2",
    "xanthone": "O=c1c2ccccc2oc3ccccc13",
}

# Sustituyentes inclinados (arilos girados y grupos 3D) y polares
TILTED_POLAR_GROUPS: List[Tuple[str, str]] = [
    ("o_tolyl", "[*]c1ccccc1C"),
    ("cn_phenyl", "[*]c1ccc(C#N)cc1"),
    ("no2_phenyl", "[*]c1ccc([N+](=O)[O-])cc1"),
    ("dif_phenyl", "[*]c1c(F)cccc1F"),
    ("pyridyl", "[*]c1ccncc1"),
    ("ome_phenyl", "[*]c1ccc(OC)cc1"),
    ("cl_phenyl", "[*]c1ccc(Cl)cc1"),
    ("br_phenyl", "[*]c1ccc(Br)cc1"),
    ("cooh_phenyl", "[*]c1ccc(C(=O)O)cc1"),
    ("sulfonyl", "[*]S(=O)(=O)C"),
    ("cf3", "[*]C(F)(F)F"),
    ("dm_amide", "[*]C(=O)N(C)C"),
    ("acetoxy", "[*]OC(=O)C"),
    ("hydroxy_ipr", "[*]C(C)(C)O"),
    ("ester", "[*]C(=O)OC"),
    ("nme2", "[*]N(C)C"),
    ("tbutyl", "[*]C(C)(C)C"),
]

COMPACT_POLAR_GROUPS: List[Tuple[str, str]] = [
    ("nitro", "[*][N+](=O)[O-]"),
    ("cyano", "[*]C#N"),
    ("carboxyl", "[*]C(=O)O"),
    ("acetyl", "[*]C(=O)C"),
    ("methoxy", "[*]OC"),
    ("hydroxyl", "[*]O"),
    ("chloro", "[*]Cl"),
    ("bromo", "[*]Br"),
    ("fluoro", "[*]F"),
]

# Moleculas dificiles de referencia (inclinadas / polares / multi-anillo)
CURATED_HARD: List[Tuple[str, str, str]] = [
    ("hard_rubrene", "curated", "c1ccc2c(c1)c(-c3ccccc3)c4c(-c5ccccc5)c6ccccc6c(-c7ccccc7)c4c2-c8ccccc8"),
    ("hard_dpa_dicyano", "curated", "N#Cc1ccc(-c2c3ccccc3c(-c4ccc(C#N)cc4)c5ccccc25)cc1"),
    ("hard_diphenyl_pdi", "curated", "C1=CC2=C3C(=CC=C4C3=C1C5=C6C4=CC=C7C6=C(C=C5)C(=O)N(c8ccccc8)C7=O)C(=O)N(c9ccccc9)C2=O"),
    ("hard_tpe_dinitro", "curated", "O=[N+]([O-])c1ccc(C(=C(c2ccccc2)c3ccc([N+](=O)[O-])cc3)c4ccccc4)cc1"),
    ("hard_binaphthyl_diol_dibromo", "curated", "Oc1c(Br)cc2ccccc2c1-c3c(O)c(Br)cc4ccccc34"),
]

POLAR_ATOMIC_NUMS = {7, 8, 9, 15, 16, 17, 35, 53}


def attach_substituents(core_mol: Chem.Mol, site_subs: List[Tuple[int, str]]) -> Optional[Chem.Mol]:
    mol = Chem.Mol(core_mol)
    for site_idx, sub_smi in site_subs:
        frag = Chem.MolFromSmiles(sub_smi)
        if frag is None:
            return None
        dummy_atoms = [a.GetIdx() for a in frag.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummy_atoms) != 1:
            return None
        dummy_idx = dummy_atoms[0]
        neighbors = frag.GetAtomWithIdx(dummy_idx).GetNeighbors()
        if len(neighbors) != 1:
            return None
        attach_idx = neighbors[0].GetIdx()

        offset = mol.GetNumAtoms()
        combo = Chem.CombineMols(mol, frag)
        rw = Chem.RWMol(combo)
        rw.AddBond(site_idx, offset + attach_idx, Chem.BondType.SINGLE)
        rw.RemoveAtom(offset + dummy_idx)
        mol = rw.GetMol()

    try:
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def pick_crowded_sites(core_mol: Chem.Mol, k: int, rng: random.Random) -> List[int]:
    """Elige posiciones aromaticas cH priorizando vecinos cercanos para forzar inclinacion esterica."""
    valid = [
        a.GetIdx()
        for a in core_mol.GetAtoms()
        if a.GetIsAromatic() and a.GetSymbol() == "C" and a.GetTotalNumHs() > 0
    ]
    if len(valid) < k:
        return []

    first = rng.choice(valid)
    chosen = [first]
    dist_mat = Chem.GetDistanceMatrix(core_mol)

    while len(chosen) < k:
        remaining = [idx for idx in valid if idx not in chosen]
        # 65% probabilidad de buscar un sitio cercano (distancia topologica 1-3 -> choque ortho/bahia)
        if rng.random() < 0.65:
            near = [idx for idx in remaining if min(dist_mat[idx, c] for c in chosen) <= 3]
            pool = near if near else remaining
        else:
            pool = remaining
        chosen.append(rng.choice(pool))
    return chosen


def measure_3d_geometry(mol: Chem.Mol, seed: int) -> Optional[Tuple[float, float]]:
    """Devuelve (xy_span_A, z_span_A) tras alineacion al plano principal por SVD."""
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol_h, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol_h, params) != 0:
            return None
    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=150)

    conf = mol_h.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol_h.GetNumAtoms())], dtype=np.float64)
    coords -= coords.mean(axis=0)
    _, _, vt = np.linalg.svd(coords)
    coords = coords @ vt.T

    xy_span = float(max(coords[:, 0].max() - coords[:, 0].min(), coords[:, 1].max() - coords[:, 1].min()))
    z_span = float(coords[:, 2].max() - coords[:, 2].min())
    return xy_span, z_span


def evaluate_candidate(
    mol: Chem.Mol,
    min_rings: int,
    min_polar: int,
    max_heavy: int,
    max_xy: float,
    min_z: float,
    max_z: float,
    seed: int,
) -> Optional[dict]:
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < 16 or n_heavy > max_heavy:
        return None
    n_arom = rdMolDescriptors.CalcNumAromaticRings(mol)
    if n_arom < min_rings:
        return None
    n_polar = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in POLAR_ATOMIC_NUMS)
    if n_polar < min_polar:
        return None

    geom = measure_3d_geometry(mol, seed=seed)
    if geom is None:
        return None
    xy_span, z_span = geom
    if xy_span > max_xy or z_span < min_z or z_span > max_z:
        return None

    return {
        "smiles": Chem.MolToSmiles(mol, canonical=True),
        "num_heavy": n_heavy,
        "num_arom_rings": n_arom,
        "num_polar_atoms": n_polar,
        "xy_span_A": round(xy_span, 2),
        "z_span_A": round(z_span, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generador de CSV con SMILES poliaromaticas, polares y 3D inclinadas")
    parser.add_argument("--output", "-o", type=str, default="data/challenging_molecules.csv")
    parser.add_argument("--count", "-n", type=int, default=200, help="Numero de moleculas a generar")
    parser.add_argument("--min-rings", type=int, default=3, help="Minimo de anillos aromaticos")
    parser.add_argument("--min-polar", type=int, default=2, help="Minimo de heteroatomos polares (N,O,F,S,Cl,Br,P,I)")
    parser.add_argument("--max-heavy", type=int, default=56, help="Maximo de atomos pesados")
    parser.add_argument("--max-xy", type=float, default=17.0, help="Tamano maximo XY en Angstroms (17 A cabe en preset large)")
    parser.add_argument("--min-z", type=float, default=1.2, help="Relieve 3D minimo en Z (Angstroms) para garantizar grupos inclinados")
    parser.add_argument("--max-z", type=float, default=6.5, help="Relieve 3D maximo en Z (Angstroms)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    seen_smiles = set()
    rows = []

    # 1. Incluir referencias dificiles curadas
    for mol_id, core_name, smi in CURATED_HARD:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        geom = measure_3d_geometry(mol, seed=args.seed)
        if geom is None:
            continue
        can_smi = Chem.MolToSmiles(mol, canonical=True)
        if can_smi in seen_smiles:
            continue
        seen_smiles.add(can_smi)
        rows.append({
            "id": mol_id,
            "smiles": can_smi,
            "core": core_name,
            "num_heavy": mol.GetNumHeavyAtoms(),
            "num_arom_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
            "num_polar_atoms": sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in POLAR_ATOMIC_NUMS),
            "xy_span_A": round(geom[0], 2),
            "z_span_A": round(geom[1], 2),
        })

    # 2. Generacion combinatoria filtrada en 3D
    core_mols = {name: Chem.MolFromSmiles(smi) for name, smi in CORES.items()}
    core_mols = {k: v for k, v in core_mols.items() if v is not None}
    core_names = list(core_mols.keys())

    attempts = 0
    max_attempts = args.count * 25
    while len(rows) < args.count and attempts < max_attempts:
        attempts += 1
        core_name = rng.choice(core_names)
        core_mol = core_mols[core_name]

        n_subs = rng.choices([1, 2, 3, 4], weights=[0.10, 0.40, 0.35, 0.15])[0]
        sites = pick_crowded_sites(core_mol, n_subs, rng)
        if not sites:
            continue

        # Garantizar al menos 1 grupo inclinado/3D + combinacion de grupos polares
        chosen_subs = [rng.choice(TILTED_POLAR_GROUPS)[1]]
        for _ in range(n_subs - 1):
            pool = TILTED_POLAR_GROUPS if rng.random() < 0.50 else COMPACT_POLAR_GROUPS
            chosen_subs.append(rng.choice(pool)[1])
        rng.shuffle(chosen_subs)

        cand = attach_substituents(core_mol, list(zip(sites, chosen_subs)))
        if cand is None:
            continue

        info = evaluate_candidate(
            cand,
            min_rings=args.min_rings,
            min_polar=args.min_polar,
            max_heavy=args.max_heavy,
            max_xy=args.max_xy,
            min_z=args.min_z,
            max_z=args.max_z,
            seed=args.seed + attempts,
        )
        if info is None or info["smiles"] in seen_smiles:
            continue

        seen_smiles.add(info["smiles"])
        idx = len(rows) + 1
        rows.append({"id": f"{core_name}_{idx:04d}", "core": core_name, **info})
        if len(rows) % 25 == 0 or len(rows) == args.count:
            print(f"[{len(rows)}/{args.count}] Generadas (intentos: {attempts})...")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "smiles", "core", "num_heavy", "num_arom_rings", "num_polar_atoms", "xy_span_A", "z_span_A"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nListo: {len(rows)} moleculas guardadas en '{out_path}'")
    if rows:
        avg_rings = np.mean([r["num_arom_rings"] for r in rows])
        avg_polar = np.mean([r["num_polar_atoms"] for r in rows])
        avg_z = np.mean([r["z_span_A"] for r in rows])
        print(f"Promedio -> anillos aromaticos: {avg_rings:.1f} | atomos polares: {avg_polar:.1f} | relieve Z: {avg_z:.2f} A")


if __name__ == "__main__":
    main()

"""Parallel scaling of ORCA on a molecule the size of the candidates (environment check).

Usage: python scripts/p0_orca_escalado.py            (reads configs/orca.yaml)
Builds the geometry with RDKit (ETKDG + MMFF, fixed seed), runs one EnGrad per number of processes, one after the
other, and writes results/tables/p0_orca_escalado.csv.
"""
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(__file__).parents[1]
cfg = yaml.safe_load(open(ROOT / "configs/orca.yaml"))
b = cfg["escalado"]
work = ROOT / b["carpeta"]
work.mkdir(parents=True, exist_ok=True)

mol = Chem.AddHs(Chem.MolFromSmiles(b["smiles"]))
assert AllChem.EmbedMolecule(mol, randomSeed=cfg["semilla"]) == 0
AllChem.MMFFOptimizeMolecule(mol)
pos = mol.GetConformer().GetPositions()
xyz = "\n".join(f"{a.GetSymbol()} {x:.6f} {y:.6f} {z:.6f}" for a, (x, y, z) in zip(mol.GetAtoms(), pos))
rows = []
for n in b["nprocs"]:
    inp = work / f"n{n:02d}.inp"
    inp.write_text(f"! {b['palabras_clave']}\n%maxcore {cfg['maxcore_MB']}\n%pal nprocs {n} end\n* xyz 0 1\n{xyz}\n*\n")
    t0 = time.time()
    subprocess.run([str(ROOT / "scripts/orca_run.sh"), str(inp)], check=False)
    wall = time.time() - t0
    out = inp.with_suffix(".out").read_text(errors="ignore")
    e = re.findall(r"FINAL SINGLE POINT ENERGY\s+(\S+)", out)
    rows.append({"nprocs": n, "pared_s": round(wall, 1), "ok": "ORCA TERMINATED NORMALLY" in out,
                 "energia_Eh": float(e[-1]) if e else None, "atomos": mol.GetNumAtoms(),
                 "atomos_pesados": mol.GetNumHeavyAtoms(), "metodo": b["palabras_clave"]})
    print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df["nucleo_s"] = df.pared_s * df.nprocs
df["eficiencia"] = (df.pared_s.iloc[0] * df.nprocs.iloc[0]) / df.nucleo_s
df.to_csv(ROOT / "results/tables/p0_orca_escalado.csv", index=False)
print(df.to_string(index=False))

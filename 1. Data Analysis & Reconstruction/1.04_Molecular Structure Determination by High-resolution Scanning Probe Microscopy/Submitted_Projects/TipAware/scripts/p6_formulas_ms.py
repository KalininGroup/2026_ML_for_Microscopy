"""Which variants of molecule 4 have a formula present in the mass table of the acetone extract?

Usage: python -I scripts/p6_formulas_ms.py
The table `Formulas-CnHnNnOn-DBE-Acetone.txt` (Zenodo 18891055) lists C, H, N, O and DBE. 69 % of its rows have an
odd H count, which indicates ions; so the neutral formula of each variant is searched with one H more (protonated) and
one H less (deprotonated). It only covers C, H, N, O: variants with S cannot be checked here.
Match by elemental composition; a formula in the table does not prove it is this molecule.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
g = pd.read_csv(ROOT / "results/tables/p2_variantes_v3_geometria.csv").drop_duplicates("grupo")
rows = [l.split() for l in open(ROOT / "data/raw/zenodo_18891055/Formulas-CnHnNnOn-DBE-Acetone.txt", errors="ignore").read().split("\n")[1:] if l.strip()]
T = np.array([r[:5] for r in rows if len(r) >= 5], float)
have = {tuple(map(int, r[:4])) for r in T}


def formula(smi):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(smi)
    f = CalcMolFormula(m)
    c = {el: int(n or 1) for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f)}
    return f, c


out = []
for _, r in g.iterrows():
    f, c = formula(r.smiles)
    C, H, N, O, S = (c.get(k, 0) for k in "CHNOS")
    row = {"grupo": r.grupo, "formula_neutra": f, "con_S": S > 0}
    if S == 0:
        row["M+H_en_tabla"] = (C, H + 1, N, O) in have
        row["M-H_en_tabla"] = (C, H - 1, N, O) in have
        row["M_en_tabla"] = (C, H, N, O) in have
        row["n_formulas_mismos_C_N_O"] = int(sum((a, n, o) == (C, N, O) for a, _, n, o in have))
    out.append(row)
t = pd.DataFrame(out)
t.to_csv(ROOT / "results/tables/p6_formulas_ms_variantes.csv", index=False)
print(len(T), "fórmulas en la tabla")
print(t.to_string(index=False))

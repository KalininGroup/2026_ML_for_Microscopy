"""Proposed structure of molecule 4 (Frye-Jones et al. 2026, Fig. 10, no. 4) with the studied site R.

Usage: python scripts/fig_estructura_M4.py  → results/figures/estructura_M4_sitio_en.png (for the slides).
SMILES from `configs/simulacion.yaml` (variantes.smiles_con_R); the first wildcard is site R, the other is left as H.
"""
from pathlib import Path

import yaml
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).parents[1]
V = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))["variantes"]
m = Chem.MolFromSmiles(V["smiles_con_R"])
stars = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
rw = Chem.RWMol(m)
rw.GetAtomWithIdx(stars[1]).SetAtomicNum(1)
mol = rw.GetMol(); Chem.SanitizeMol(mol)
d = rdMolDraw2D.MolDraw2DCairo(700, 520)
o = d.drawOptions(); o.atomLabels[stars[0]] = "R"; o.addStereoAnnotation = False; o.bondLineWidth = 2; o.annotationFontScale = 0.8
o.legendFontSize = 22
hl = [stars[0]] + [n.GetIdx() for n in mol.GetAtomWithIdx(stars[0]).GetNeighbors()]
d.DrawMolecule(mol, highlightAtoms=hl, highlightAtomColors={i: (1.0, 0.75, 0.45) for i in hl},
               legend="Molecule 4 (Frye-Jones et al. 2026, Fig. 10): site R tested with 10 groups")
d.FinishDrawing()
(ROOT / "results/figures/estructura_M4_sitio_en.png").write_bytes(d.GetDrawingText())
print("escrita estructura_M4_sitio_en.png")

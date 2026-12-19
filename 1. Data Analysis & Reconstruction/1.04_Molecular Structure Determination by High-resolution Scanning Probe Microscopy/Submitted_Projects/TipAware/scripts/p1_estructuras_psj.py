"""Transcription of the structures proposed in Fig. 10 of the reference article (molecules 4, 6 and 13) to SMILES.

MANUAL TRANSCRIPTION from the figure (Frye-Jones et al. 2026, p. 15), checked by the authors against the figure;
`p1_extraer_estructuras_pdf.py` gives an automatic extraction from the PDF vector graphics. The polycyclic cores of 4 and 6 are built from an explicit bond
list read vertex by vertex, so as not to depend on a hand-typed SMILES. The article's R groups are wildcard atoms [*].

Usage: python scripts/p1_estructuras_psj.py
Writes configs/estructuras_psj.yaml and results/figures/estructuras_psj_propuestas.png
"""
from pathlib import Path

import yaml
from rdkit import Chem
from rdkit.Chem import Draw, rdMolDescriptors

ROOT = Path(__file__).parents[1]


def from_bonds(single, double, subst):
    """Construye un núcleo de carbono a partir de enlaces sencillos y dobles entre etiquetas; `subst` añade
    fragmentos: etiqueta -> SMILES cuyo primer átomo se une al carbono."""
    names = sorted({a for b in single + double for a in b})
    rw = Chem.RWMol()
    idx = {n: rw.AddAtom(Chem.Atom(6)) for n in names}
    for a, b in single:
        rw.AddBond(idx[a], idx[b], Chem.BondType.SINGLE)
    for a, b in double:
        rw.AddBond(idx[a], idx[b], Chem.BondType.DOUBLE)
    mol = rw.GetMol()
    for name, smi in subst.items():
        frag = Chem.MolFromSmiles(smi)
        n0 = mol.GetNumAtoms()
        rw = Chem.RWMol(Chem.CombineMols(mol, frag))
        rw.AddBond(idx[name], n0, Chem.BondType.SINGLE)
        mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return mol


def pairs(txt):
    return [tuple(p.split("-")) for p in txt.split()]


# Molécula 4: siete anillos de seis y uno de cinco. Etiquetas: v = anillo con R (arriba izq.), w = anillo con COOH,
# c/e/d/f/g/h/i = núcleo, j = CH2 y CH del anillo saturado, k = CH2-CH2 del anillo de cinco.
M4 = from_bonds(
    single=pairs("v2-v3 v4-v5 v6-v1 v3-w1 w1-w2 w3-w4 w5-w6 v4-c1 c2-w6 w5-e1 e2-d1 d1-c2 c1-f1 f2-g1 "
                 "f2-h1 h2-i1 i2-g1 e2-j1 j1-j2 j2-i2 i1-k1 k1-k2 k2-j2"),
    double=pairs("v1-v2 v3-v4 v5-v6 w1-w6 w2-w3 w4-w5 c1-c2 e1-e2 d1-g1 f1-f2 h1-h2 i1-i2"),
    subst={"v1": "[*]", "h1": "[*]", "w4": "C(=O)O"})

# Molécula 6: 7H-benzo[de]antraceno (a2 = CH2) con fenilo en c1 y fluoren-2-ilo en d3.
M6 = from_bonds(
    single=pairs("a1-a2 a2-a3 a3-a4 a4-a5 a5-a6 b1-b2 b3-b4 c1-c2 c3-b4 c3-d1 d2-d3 d4-c2"),
    double=pairs("a6-a1 a3-b1 b2-b3 a4-b4 a5-c1 c2-c3 d1-d2 d3-d4"),
    subst={"c1": "c1ccccc1", "d3": "c1ccc2c(c1)Cc1ccccc12"})

# Molécula 13: fenantreno (R, CH2R) – m-fenileno – naftaleno con anillo de cinco (R, CHO) y anillo de seis parcialmente saturado.
M13 = Chem.MolFromSmiles("[*]c1ccc2c(c1)c(C[*])cc1ccc(cc12)-c1cccc(c1)-c1cc2C([*])C(C=O)C3C=Cc4cccc1c4c23")

MOLS = {"4": ("M4", M4, "COOH y 2 R (quizá -CH3 y -NH2)"), "6": ("M5", M6, "sin R pendientes"),
        "13": ("M1", M13, "posible aldehído y 3 R")}
out = {"aviso": "Transcripción manual desde la Fig. 10 del PSJ; verificada por los autores contra la figura (17-12-2026). [*] = grupo R del artículo.",
       "moleculas": {}}
drawn, legends = [], []
for num, (folder, mol, nota) in MOLS.items():
    smi = Chem.MolToSmiles(mol)
    h = Chem.MolFromSmiles(smi.replace("[*]", "[H]").replace("*", "[H]"))
    ri = mol.GetRingInfo()
    out["moleculas"][num] = {
        "carpeta": folder, "smiles_con_R": smi, "smiles_R_igual_H": Chem.MolToSmiles(h),
        "formula_R_igual_H": rdMolDescriptors.CalcMolFormula(h), "n_anillos": ri.NumRings(),
        "anillos_por_tamano": {int(k): sum(len(r) == k for r in ri.AtomRings()) for k in (5, 6)},
        "carbonos_sp3_en_anillo": sum(a.GetSymbol() == "C" and a.IsInRing() and not a.GetIsAromatic()
                                      and a.GetHybridization() == Chem.HybridizationType.SP3 for a in mol.GetAtoms()),
        "enlaces_rotables_entre_unidades": rdMolDescriptors.CalcNumRotatableBonds(h), "R_segun_psj": nota,
        "verificado_por_peter": False}
    drawn.append(mol); legends.append(f"Fig. 10 nº {num} (carpeta {folder}) · {out['moleculas'][num]['formula_R_igual_H']} con R = H")
(ROOT / "configs/estructuras_psj.yaml").write_text(yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=200))
img = Draw.MolsToGridImage(drawn, molsPerRow=3, subImgSize=(520, 520), legends=legends)
img.save(ROOT / "results/figures/estructuras_psj_propuestas.png")
print(yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=200))

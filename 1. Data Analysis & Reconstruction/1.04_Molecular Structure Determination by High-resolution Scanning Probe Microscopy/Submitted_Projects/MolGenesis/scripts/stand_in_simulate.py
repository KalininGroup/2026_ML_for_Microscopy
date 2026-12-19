"""Stand-in test: add molecules that are NOT in the library and see whether the leads survive.

    python make_decoys.py <out dir>

Adds (a) 14 other polycyclic aromatic cores, bare; (b) perylene with one OH, methyl or NH2 at every distinct position;
(c) perylene with one methyl and one OH at every distinct pair of positions (the type of the field 07 candidate).
Each is embedded (RDKit), relaxed with MMFF94 with the core heavy atoms held in one plane, written in the frame
ResolveFusion uses (core centred, core normal along z, side atoms first), and simulated with the settings of
ResolveFusion/expand.py. Writes <id>.npy, <id>.xyz and decoys.json (catalog-style entries).
"""
import sys, json
from itertools import permutations
from pathlib import Path
import numpy as np
from ppafm import common as c, HighLevel as hl
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Geometry import Point3D
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
CORES = dict(benzo_a_pyrene=('c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34', 'C20H12'), benzo_e_pyrene=('c1ccc2c(c1)c1cccc3ccc4cccc2c4c13', 'C20H12'),
             benzo_ghi_perylene=('c1cc2ccc3ccc4ccc5cccc6c(c1)c2c3c4c56', 'C22H12'), coronene=('c1cc2ccc3ccc4ccc5ccc6ccc1c1c2c3c4c5c61', 'C24H12'),
             picene=('c1ccc2c(c1)ccc1c2ccc2c1ccc1ccccc12', 'C22H14'), pentaphene=('c1ccc2cc3c(ccc4cc5ccccc5cc34)cc2c1', 'C22H14'),
             dibenz_ah_anthracene=('c1ccc2c(c1)ccc1cc3c(ccc4ccccc34)cc12', 'C22H14'), benz_a_anthracene=('c1ccc2cc3c(ccc4ccccc34)cc2c1', 'C18H12'),
             triphenylene=('c1ccc2c(c1)c1ccccc1c1ccccc21', 'C18H12'), fluoranthene=('c1ccc2c(c1)-c1cccc3cccc-2c13', 'C16H10'),
             benzo_k_fluoranthene=('c1ccc2cc3c(cc2c1)-c1cccc2cccc-3c12', 'C20H12'), hexacene=('c1ccc2cc3cc4cc5cc6ccccc6cc5cc4cc3cc2c1', 'C26H16'),
             heptacene=('c1ccc2cc3cc4cc5cc6cc7ccccc7cc6cc5cc4cc3cc2c1', 'C30H18'), anthanthrene=('c1cc2ccc3cc4cccc5ccc6cc(c1)c2c3c6c45', 'C22H12'))
PERYLENE = 'c1cc2cccc3c2c(c1)c1cccc2cccc3c12'
def simulate(xyz):
    p = c.PpafmParameters(PBC=False, gridN=[144, 144, 60], gridA=[30., 0, 0], gridB=[0, 30., 0], gridC=[0, 0, 12.], scanMin=[4., 4., 8.7], scanMax=[26., 26., 11.7], scanStep=[.4, .4, .1], probeType='O', klat=.5, krad=20.)
    ff, _, _, lv = hl.computeLJ(str(xyz), None, geometry_format='xyz', parameters=p)
    f = hl.perform_relaxation(lv, ff, parameters=p)[0]
    return np.array([c.Fz2df(f, .1, 1800., 30000., amplitude=amp).T[[0, 4, 8, 12, 16]] for amp in (1., 1.2, 1.4)], dtype='f')
def isomers(core, groups):
    m = Chem.MolFromSmiles(core); sites = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == 'C' and a.GetIsAromatic() and a.GetTotalNumHs() == 1]
    for attach in permutations(sites, len(groups)):
        r = Chem.RWMol(m)
        for site, element in zip(attach, groups): r.AddBond(site, r.AddAtom(Chem.Atom(element)), Chem.BondType.SINGLE)
        Chem.SanitizeMol(r)
        yield Chem.RenumberAtoms(r, list(range(m.GetNumAtoms(), r.GetNumAtoms())) + list(range(m.GetNumAtoms()))), attach
def build(key, core, group, m, ncore):
    h = Chem.AddHs(m); ids = AllChem.EmbedMultipleConfs(h, numConfs=4, randomSeed=73); assert len(ids), 'embed'
    e = AllChem.MMFFOptimizeMoleculeConfs(h, maxIters=2000); conf = int(np.argmin([r[1] for r in e])); xyz = h.GetConformer(conf).GetPositions()
    s = m.GetNumAtoms() - ncore; cidx = list(range(s, m.GetNumAtoms())); xyz = xyz - xyz[cidx].mean(0)
    ax = np.linalg.svd(xyz[cidx], full_matrices=False)[2]; ax[-1] *= np.linalg.det(ax); pos = xyz @ ax.T; span0 = float(np.ptp(pos[cidx, 2])); pos[cidx, 2] = 0.0
    cf = h.GetConformer(conf)
    for i, r in enumerate(pos): cf.SetAtomPosition(i, Point3D(*map(float, r)))
    ff = AllChem.MMFFGetMoleculeForceField(h, AllChem.MMFFGetMoleculeProperties(h), confId=conf)
    for i in cidx: ff.MMFFAddPositionConstraint(int(i), 0.0, 1.0e4)
    ff.Initialize(); ff.Minimize(maxIts=5000); pos = h.GetConformer(conf).GetPositions(); el = [a.GetSymbol() for a in h.GetAtoms()]
    path = out / (key + '.xyz'); path.write_text(f'{len(pos)}\nPPAFM cell coordinates in angstroms\n' + ''.join(f'{a} {x+15:.6f} {y+15:.6f} {z+2:.6f} 0.0\n' for a, (x, y, z) in zip(el, pos)))
    df = simulate(path); assert np.isfinite(df).all(); np.save(out / (key + '.npy'), df)
    return dict(id=key, core=core, group=group, smiles=Chem.MolToSmiles(m), formula=rdMolDescriptors.CalcMolFormula(m), elements=el, coords=pos.tolist(),
                bonds=[[b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble()] for b in h.GetBonds()], side_atoms=s, core_span_before_flattening=span0, decoy=True)
items, skipped, seen = [], [], set()
def save(): (out / 'decoys.json').write_text(json.dumps(dict(items=items, skipped=skipped)))
for name, (smi, formula) in CORES.items():
    m = Chem.MolFromSmiles(smi)
    if m is None or rdMolDescriptors.CalcMolFormula(m) != formula or not all(a.GetIsAromatic() for a in m.GetAtoms()):
        skipped.append(dict(id=name, reason='SMILES did not give the expected formula or is not fully aromatic', got=None if m is None else rdMolDescriptors.CalcMolFormula(m))); print('SKIP', name, flush=True); continue
    try: items.append(build(name + '_H', name, 'H', m, m.GetNumAtoms())); print(name, formula, flush=True)
    except Exception as ex: skipped.append(dict(id=name, reason=repr(ex))); print('ERROR', name, repr(ex), flush=True)
    save()
n0 = Chem.MolFromSmiles(PERYLENE).GetNumAtoms()
for code, groups, cap in [('OH', 'O', 9), ('Me', 'C', 9), ('NH2', 'N', 9), ('MeOH', 'CO', 80)]:
    k = 0
    for mol, sites in isomers(PERYLENE, groups):
        smi = Chem.MolToSmiles(mol)
        if smi in seen: continue
        seen.add(smi); key = 'perylene_x' + code + '_' + '-'.join(map(str, sites))
        try: d = build(key, 'perylene', 'x' + code + '_' + '-'.join(map(str, sites)), mol, n0); d.update(sites=list(sites), substituents=list(groups)); items.append(d); print(key, d['formula'], smi, flush=True)
        except Exception as ex: skipped.append(dict(id=key, reason=repr(ex))); print('ERROR', key, repr(ex), flush=True)
        save(); k += 1
        if k >= cap: break
print('DONE', len(items), len(skipped))

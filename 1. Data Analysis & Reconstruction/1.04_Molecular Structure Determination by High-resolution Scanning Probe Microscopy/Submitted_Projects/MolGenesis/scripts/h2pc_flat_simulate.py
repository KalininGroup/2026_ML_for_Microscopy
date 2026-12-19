"""Re-simulate H2Pc with the team's exact PPAFM settings (ResolveFusion/expand.py: simulate) for three geometries:
the library's buckled one (reproduction check), the same with every atom projected onto the mean plane, and an
MMFF94 geometry. Also PTCDA as a second reproduction check.   python flat_sim.py <dir with H2Pc_ref.xyz, .mol, PTCDA_ref.xyz>"""
import sys, json
from pathlib import Path
import numpy as np
from ppafm import common as c, HighLevel as hl
from rdkit import Chem
from rdkit.Chem import AllChem
d = Path(sys.argv[1])
def simulate(xyz):
    p = c.PpafmParameters(PBC=False, gridN=[144, 144, 60], gridA=[30., 0, 0], gridB=[0, 30., 0], gridC=[0, 0, 12.], scanMin=[4., 4., 8.7], scanMax=[26., 26., 11.7], scanStep=[.4, .4, .1], probeType='O', klat=.5, krad=20.)
    ff, _, _, lv = hl.computeLJ(str(xyz), None, geometry_format='xyz', parameters=p)
    f = hl.perform_relaxation(lv, ff, parameters=p)[0]
    return np.array([c.Fz2df(f, .1, 1800., 30000., amplitude=amp).T[[0, 4, 8, 12, 16]] for amp in (1., 1.2, 1.4)], dtype='f')
def read(path):
    L = Path(path).read_text().splitlines()[2:]; el = [l.split()[0] for l in L]; xyz = np.array([[float(v) for v in l.split()[1:4]] for l in L]); return el, xyz
def write(path, el, xyz):
    Path(path).write_text(f'{len(el)}\nPPAFM cell coordinates in angstroms\n' + ''.join(f'{e} {x:.6f} {y:.6f} {z:.6f} 0.0\n' for e, (x, y, z) in zip(el, xyz)))
info = {}
el, xyz = read(d / 'H2Pc_ref.xyz'); heavy = np.array([e != 'H' for e in el]); info['buckled_heavy_span_A'] = float(np.ptp(xyz[heavy, 2]))
np.save(d / 'H2Pc_buckled_resim.npy', simulate(d / 'H2Pc_ref.xyz'))
np.save(d / 'PTCDA_resim.npy', simulate(d / 'PTCDA_ref.xyz'))
flat = xyz.copy(); flat[:, 2] = xyz[heavy, 2].mean(); write(d / 'H2Pc_flat_projected.xyz', el, flat); np.save(d / 'H2Pc_flat_projected.npy', simulate(d / 'H2Pc_flat_projected.xyz'))
m = Chem.MolFromMolFile(str(d / 'H2Pc_ref.mol'), removeHs=False)
try:
    ok = AllChem.MMFFOptimizeMolecule(m, maxIters=5000); pos = m.GetConformer().GetPositions(); hv = np.array([a.GetSymbol() != 'H' for a in m.GetAtoms()])
    pos = pos - pos[hv].mean(0); ax = np.linalg.svd(pos[hv], full_matrices=False)[2]; ax[-1] *= np.linalg.det(ax); pos = pos @ ax.T
    info['mmff_converged_flag'] = int(ok); info['mmff_heavy_span_A'] = float(np.ptp(pos[hv, 2]))
    # put it in the same frame as the library entry: same in-plane rotation is not guaranteed, the matcher searches rotation anyway
    out = pos + np.array([15., 15., 2.]); write(d / 'H2Pc_mmff.xyz', [a.GetSymbol() for a in m.GetAtoms()], out); np.save(d / 'H2Pc_mmff.npy', simulate(d / 'H2Pc_mmff.xyz'))
    info['mmff_coords_centered'] = pos.tolist()
except Exception as e:
    info['mmff_error'] = repr(e)
info['flat_coords_centered'] = (flat - np.array([15., 15., 2.])).tolist(); info['elements'] = el
(d / 'flat_info.json').write_text(json.dumps(info)); print({k: v for k, v in info.items() if 'coords' not in k and k != 'elements'})

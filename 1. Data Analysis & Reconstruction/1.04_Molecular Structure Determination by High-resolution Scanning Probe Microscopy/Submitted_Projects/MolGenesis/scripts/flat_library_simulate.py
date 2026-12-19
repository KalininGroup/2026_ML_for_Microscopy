"""Re-simulate every library model whose aromatic core is not flat, with the core held flat.

    python flat_all.py <ResolveFusion dir (read only)> <out dir> [threshold in angstrom, default 0.3]

For each catalog entry whose core heavy atoms span more than the threshold out of the core's own best plane:
the core heavy atoms are set to z = 0 and held there (position constraints), everything else (side groups, all
hydrogens) is relaxed with MMFF94 (UFF if MMFF has no parameters), and the result is simulated with the settings of
ResolveFusion/expand.py. Writes <id>.npy, <id>.xyz and flat_all.json (new coordinates, spans before and after).
"""
import sys, json
from pathlib import Path
import numpy as np
from ppafm import common as c, HighLevel as hl
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
rf, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
def simulate(xyz):
    p = c.PpafmParameters(PBC=False, gridN=[144, 144, 60], gridA=[30., 0, 0], gridB=[0, 30., 0], gridC=[0, 0, 12.], scanMin=[4., 4., 8.7], scanMax=[26., 26., 11.7], scanStep=[.4, .4, .1], probeType='O', klat=.5, krad=20.)
    ff, _, _, lv = hl.computeLJ(str(xyz), None, geometry_format='xyz', parameters=p)
    f = hl.perform_relaxation(lv, ff, parameters=p)[0]
    return np.array([c.Fz2df(f, .1, 1800., 30000., amplitude=amp).T[[0, 4, 8, 12, 16]] for amp in (1., 1.2, 1.4)], dtype='f')
cat = json.loads((rf / 'catalog.json').read_text()); res = {}
for g in cat:
    key = g['id']; el = g['elements']; xyz = np.array(g['coords'], float); heavy = np.array([e != 'H' for e in el]); nh = int(heavy.sum()); s = g['side_atoms']
    core = np.arange(s, nh); span = float(np.ptp(xyz[core, 2]))
    if span <= thr or key == 'H2Pc_ref': continue
    try:
        m = Chem.MolFromMolFile(str(rf / 'library' / (key + '.mol')), removeHs=False)
        assert [a.GetSymbol() for a in m.GetAtoms()] == el, 'atom order'
        conf = m.GetConformer(); new = xyz.copy(); new[core, 2] = 0.0
        for i, r in enumerate(new): conf.SetAtomPosition(i, Point3D(*map(float, r)))
        if AllChem.MMFFHasAllMoleculeParams(m):
            ff = AllChem.MMFFGetMoleculeForceField(m, AllChem.MMFFGetMoleculeProperties(m)); kind = 'MMFF94'
            for i in core: ff.MMFFAddPositionConstraint(int(i), 0.0, 1.0e4)
        else:
            ff = AllChem.UFFGetMoleculeForceField(m); kind = 'UFF'
            for i in core: ff.UFFAddPositionConstraint(int(i), 0.0, 1.0e4)
        ff.Initialize(); conv = ff.Minimize(maxIts=5000); pos = m.GetConformer().GetPositions()
        path = out / (key + '.xyz')
        path.write_text(f'{len(pos)}\nPPAFM cell coordinates in angstroms\n' + ''.join(f'{e} {x+15:.6f} {y+15:.6f} {z+2:.6f} 0.0\n' for e, (x, y, z) in zip(el, pos)))
        df = simulate(path); assert np.isfinite(df).all(); np.save(out / (key + '.npy'), df)
        res[key] = dict(core=g['core'], span_before=span, span_after=float(np.ptp(pos[core, 2])), all_heavy_span_after=float(np.ptp(pos[heavy, 2])), force_field=kind, converged=int(conv) == 0, coords=pos.tolist())
        print(key, round(span, 2), '->', round(res[key]['span_after'], 3), kind, flush=True)
    except Exception as e:
        res[key] = dict(error=repr(e), span_before=span); print(key, 'ERROR', repr(e), flush=True)
    (out / 'flat_all.json').write_text(json.dumps(res))
print('DONE', len(res), sum('error' in v for v in res.values()))

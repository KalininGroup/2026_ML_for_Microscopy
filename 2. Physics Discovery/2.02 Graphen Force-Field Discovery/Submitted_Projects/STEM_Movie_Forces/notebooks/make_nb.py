"""Build g22_hole_kicks.ipynb: MACE beam kicks on edge C at a real hole (structures embedded)."""
import json, numpy as np, nbformat as nbf, sys
sys.argv=['x']; exec(open('edge/fig_hole.py').read().split("F,I=21,1771")[0].split("plt.rcParams")[0])  # imports
src=open('edge/fig_hole.py').read(); h0=src.index('def pick'); h1=src.index('F,I=21,1771'); exec(src[h0:h1])
a=json.load(open('edge/e9_MACE.json'))['a']; S={}
from ase.io import read
for cfg in ['edgeSi','innerSi']:
    si,near,far,edge=pick(cfg,a); at=read(f'edge/hole_MACE_{cfg}.xyz'); P=at.positions
    far2=max([k for k in edge if k not in (si,far) and np.linalg.norm(P[k]-P[si])>6 and np.linalg.norm(P[k]-P[far])>3],key=lambda k:np.linalg.norm(P[k]-P[si]))
    import io; buf=io.StringIO(); at.write(buf,format='extxyz'); S[cfg]=dict(xyz=buf.getvalue(),si=int(si),targets={'near_Si':int(near),'far_1':int(far),'far_2':int(far2)})
md=f"""# 2.2 – Beam kicks at a real hole edge (MACE-MP-0)
In the movie, hole-edge C bonded to Si is lost **1.55×** more often than edge C far from Si, i.e. a ~**1.3 eV** lower displacement threshold (McKinley–Feshbach, 100 kV).
Here we find that threshold directly: in a graphene sheet with a ~0.9 nm hole (structures from our CPU runs, embedded below), give one edge C a kick
perpendicular to the sheet and run MD; bisection on the kick energy (10–22 eV, to 0.25 eV) gives the lowest energy at which the C leaves.
Two Si positions (on the edge / one row in) × three edge C each (bonded to Si, and two far from Si).

**Runtime:** T4 GPU, about 1 h (runs where the C leaves stop early). Runtime → Change runtime type → T4 GPU, then Run all. At the end `g22_hole_kicks.json` (and two .extxyz trajectories) download automatically."""
c1="!pip -q install mace-torch ase 2>&1 | tail -2"
c2='''import numpy as np, json, time, io, warnings; warnings.filterwarnings('ignore')
from ase.io import read
from ase.optimize import FIRE
from ase.md.verlet import VelocityVerlet
from ase.neighborlist import neighbor_list
from ase import units
import torch; DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device', DEV)
from mace.calculators import mace_mp
CALC = mace_mp(model='medium', default_dtype='float32', device=DEV)
EMAX = 2 * 100 * (100 + 2 * 510.999) / (12.011 * 931494.0) * 1000; print('max energy to C at 100 keV: %.2f eV' % EMAX)'''
c3="S = json.loads(r'''"+json.dumps(S)+"''')\nfor k, v in S.items(): print(k, 'Si', v['si'], 'targets', v['targets'])"
c4='''STEPS, DT = 800, 0.5          # 400 fs
def base(cfg):
    at = read(io.StringIO(S[cfg]['xyz']), format='extxyz'); at.pbc = [True, True, False]; at.calc = CALC   # no z periodicity: a free C must not come back through the box
    FIRE(at, logfile=None).run(fmax=0.02, steps=300)          # remove float32 residual forces
    return at
def kick(at0, k, E, keep=False):
    at = at0.copy(); at.calc = CALC; v = np.zeros((len(at), 3)); v[k, 2] = np.sqrt(2 * E / at.get_masses()[k]); at.set_velocities(v)
    dyn = VelocityVerlet(at, DT * units.fs); traj = []; z0 = np.median(at0.positions[:, 2])
    for s in range(STEPS // 20):
        dyn.run(20)
        if keep: traj.append(at.copy())
        if abs(at.positions[k, 2] - z0) > 6.0 and not keep: break        # clearly gone: stop early
    d = np.delete(at.get_distances(k, range(len(at)), mic=True), k).min()       # nearest atom to the kicked C
    dz = at.positions[k, 2] - z0
    return ('ejected' if d > 3.0 else 'stays'), float(d), float(dz), traj
RES = {}; t0 = time.time()
for cfg in S:
    at0 = base(cfg); RES[cfg] = {}
    for lab, k in S[cfg]['targets'].items():
        runs = []; lo, hi = 10.0, 22.0
        o, d, dz, _ = kick(at0, k, hi); runs.append((hi, o, d, dz))
        if o == 'stays': RES[cfg][lab] = dict(threshold_eV='>22', runs=runs); print(cfg, lab, '> 22 eV'); continue
        while hi - lo > 0.25:
            mid = round((lo + hi) / 2 * 8) / 8; o, d, dz, _ = kick(at0, k, mid); runs.append((mid, o, d, dz))
            if o == 'ejected': hi = mid
            else: lo = mid
        RES[cfg][lab] = dict(threshold_eV=hi, last_stay_eV=lo, runs=runs)
        print(f'{cfg:8s} {lab:7s} threshold {hi:.2f} eV  ({time.time()-t0:.0f} s)', flush=True)
    t = RES[cfg]; far = [t[x]['threshold_eV'] for x in ('far_1', 'far_2') if x in t and isinstance(t[x]['threshold_eV'], float)]
    if 'near_Si' in t and isinstance(t['near_Si']['threshold_eV'], float) and far: t['gap_near_minus_far_eV'] = t['near_Si']['threshold_eV'] - float(np.mean(far))
json.dump(RES, open('g22_hole_kicks.json', 'w'), indent=1)
print('\\nGap (edge C bonded to Si minus far edge C), data: about -1.3 eV (-0.4 to -2.2):')
for cfg in RES: print(cfg, RES[cfg].get('gap_near_minus_far_eV'))'''
c5='''# Save one trajectory per Si position at the near-Si threshold (for a movie), then download everything
from ase.io import write
for cfg in RES:
    th = RES[cfg]['near_Si']['threshold_eV']
    if isinstance(th, float):
        _, _, _, tr = kick(base(cfg), S[cfg]['targets']['near_Si'], th, keep=True); write(f'hole_kick_{cfg}_{th:.2f}eV.extxyz', tr)
try:
    from google.colab import files; import glob
    for f in ['g22_hole_kicks.json'] + glob.glob('hole_kick_*.extxyz'): files.download(f)
except Exception as e: print('download by hand:', e)'''
nb=nbf.v4.new_notebook(); nb.cells=[nbf.v4.new_markdown_cell(md)]+[nbf.v4.new_code_cell(c) for c in (c1,c2,c3,c4,c5)]
nb.metadata['accelerator']='GPU'; nb.metadata['colab']={'gpuType':'T4'}
nbf.write(nb,'colab_hole/g22_hole_kicks.ipynb'); print({k:v['targets'] for k,v in S.items()})

# Part C: 3-D lifting of all 50 STEM frames with MACE-MP-0 on the GPU (x, y = measured positions, heights relaxed)
!pip -q install mace-torch 2>&1 | tail -1
import torch, numpy as np, json, time, os
from ase import Atoms
from ase.constraints import FixCartesian, FixAtoms
from ase.optimize import FIRE
from ase.build import graphene
from mace.calculators import mace_mp
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device', DEV)
MACE = mace_mp(model='medium', default_dtype='float32', device=DEV)
def e_a(a):
    g = graphene(a=a, vacuum=8.0); g.pbc = True; g.calc = MACE; return g.get_potential_energy()
A_ = np.linspace(2.40, 2.54, 8); p_ = np.polyfit(A_, [e_a(x) for x in A_], 2); ACC_M = -p_[1] / 2 / p_[0] / np.sqrt(3)
print('MACE C-C %.4f A' % ACC_M)
FR = json.loads(r'''__FRAMES__''')
RESC = json.load(open(f'{OUT}/lift_frames_MACE.json')) if os.path.exists(f'{OUT}/lift_frames_MACE.json') else {'acc': ACC_M, 'frames': {}}
STEPS = __STEPS__
for fr in FR:
    if fr['key'] in RESC['frames']: continue
    t0 = time.time(); xy = np.array(fr['xy']) * ACC_M; n = len(xy)
    sym = ['C'] * n
    for k in fr['si']: sym[k] = 'Si'
    at = Atoms(sym, positions=np.c_[xy, np.zeros(n)], cell=[xy[:, 0].max() + 30, xy[:, 1].max() + 30, 30], pbc=False); at.center()
    for k in fr['si']: at.positions[k, 2] += 1.0
    lo, hi = xy.min(0), xy.max(0); border = np.nonzero(np.any((xy - lo < 4.0) | (hi - xy < 4.0), axis=1))[0]
    at.set_constraint([FixAtoms(indices=border), FixCartesian(np.setdiff1d(np.arange(n), border), mask=(1, 1, 0))])
    at.calc = MACE; FIRE(at, logfile=None).run(fmax=0.05, steps=STEPS)
    z = at.positions[:, 2] - np.median(at.positions[:, 2])
    RESC['frames'][fr['key']] = dict(z=np.round(z, 3).tolist(), si=fr['si'], n=n)
    json.dump(RESC, open(f'{OUT}/lift_frames_MACE.json', 'w'))
    print(fr['key'], n, 'atoms | Si height median %.2f A' % np.median(z[fr['si']]) if fr['si'] else '', f'| {time.time() - t0:.0f} s', flush=True)
print('Part C done')

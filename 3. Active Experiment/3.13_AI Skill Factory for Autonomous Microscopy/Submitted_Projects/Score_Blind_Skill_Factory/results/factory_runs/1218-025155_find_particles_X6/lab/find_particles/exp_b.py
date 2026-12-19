"""Experiment B: try3 skill with a longer big-frame exposure (BIG_S from argv[1]); record images + truth."""
import importlib.util
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, 'external/repo')
from factory.twin import twin, bench

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SK = 'results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try3/skill.py'
spec = importlib.util.spec_from_file_location('t3b', SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.BIG_S = float(sys.argv[1])
seed = int(sys.argv[2])
tag = sys.argv[3]
sk = bench()
rec = []
orig = mod._grab


def grab(m, n, t):
    t0 = time.time()
    a, px = orig(m, n, t)
    rec.append(dict(n=n, t=t, px=px, img=a.astype(np.float32), wall=time.time() - t0))
    return a, px


mod._grab = grab
with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, 'find_particles', seed)
    t0 = time.time()
    out = mod.run(m, **params)
    dt = time.time() - t0
    ox, oy = truth['offset_nm']
    cx, cy = truth['centre_nm']
    from mlm3 import skills as S
    ps = S._particles('MgO_Au_ZnO_powder', cx + ox - 4500, cy + oy - 4500, cx + ox + 4500, cy + oy + 4500)
    tl = []
    for p in ps:
        s = p['size_nm']
        tl.append(dict(x=p['x_nm'] - ox, y=p['y_nm'] - oy, deq=float(p['equivalent_diameter_nm']), pop=p['population'],
                       a=s.get('a'), d=s.get('d'), L=s.get('L')))
    res = dict(seed=seed, params=params, truth=tl, centre=(cx, cy), offset=(ox, oy), out=out, imgs=rec[:], sec=dt)
    pickle.dump(res, open(LAB + '%s_seed%d.pkl' % (tag, seed), 'wb'))
    print(seed, tag, 'BIG_S', mod.BIG_S, 'sec %.1f' % dt, 'walls', [round(r['wall'], 1) for r in rec if r['n'] >= 1024],
          'big median counts', float(np.median(rec[-1]['img'])), 'max', float(rec[-1]['img'].max()), flush=True)

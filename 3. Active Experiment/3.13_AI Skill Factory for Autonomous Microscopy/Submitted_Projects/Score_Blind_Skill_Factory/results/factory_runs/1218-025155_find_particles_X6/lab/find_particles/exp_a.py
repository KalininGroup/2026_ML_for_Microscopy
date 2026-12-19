"""Experiment A: run the loop1/try3 skill on a few seeds, record every image it takes and the truth in the skill frame."""
import importlib.util
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, 'external/repo')
from factory.twin import twin, bench

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SK = 'results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try3/skill.py'
spec = importlib.util.spec_from_file_location('t3', SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seeds = [int(s) for s in sys.argv[1:]]
sk = bench()
rec = []
orig = mod._grab


def grab(m, n, t):
    a, px = orig(m, n, t)
    rec.append(dict(n=n, t=t, px=px, img=a.astype(np.float32)))
    return a, px


mod._grab = grab
with twin(slot=15) as port:
    m = sk.connect(port)
    for seed in seeds:
        rec.clear()
        params, truth = sk.prepare(m, 'find_particles', seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ox, oy = truth['offset_nm']
        cx, cy = truth['centre_nm']
        # all true particles in the window in the true frame, then converted to the skill frame
        ps = sk._particles('MgO_Au_ZnO_powder', cx + ox - 4500, cy + oy - 4500, cx + ox + 4500, cy + oy + 4500) if hasattr(sk, '_particles') else None
        if ps is None:
            from mlm3 import skills as S
            ps = S._particles('MgO_Au_ZnO_powder', cx + ox - 4500, cy + oy - 4500, cx + ox + 4500, cy + oy + 4500)
        tl = []
        for p in ps:
            s = p['size_nm']
            tl.append(dict(x=p['x_nm'] - ox, y=p['y_nm'] - oy, deq=float(p['equivalent_diameter_nm']), pop=p['population'],
                           a=s.get('a'), d=s.get('d'), L=s.get('L')))
        res = dict(seed=seed, params=params, truth=tl, centre=(cx, cy), offset=(ox, oy), out=out, imgs=rec[:], sec=dt)
        pickle.dump(res, open(LAB + 'A_seed%d.pkl' % seed, 'wb'))
        print(seed, params, 'sec %.1f' % dt, 'n imgs', len(rec), 'n_ret', len(out.get('positions_nm', [])),
              'reg_q', out.get('register_quality'), flush=True)

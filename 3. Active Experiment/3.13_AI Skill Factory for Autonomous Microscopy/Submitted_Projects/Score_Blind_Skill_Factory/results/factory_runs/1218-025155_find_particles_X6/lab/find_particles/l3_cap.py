"""Loop 3 experiment 1: run the best skill (loop3 try0) and capture the co-added big frame + the reference + truth."""
import sys, importlib.util, pickle
sys.path.insert(0, 'external/repo')
import numpy as np
from factory.twin import twin, bench
from mlm3 import skills as K

LAB = '<repo>/results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SK = '<repo>/results/factory_runs/1218-025155_find_particles_X6/loop3/find_particles/try0/skill.py'

spec = importlib.util.spec_from_file_location('s0', SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

cap = {}
orig_coadd = mod._coadd
orig_grab = mod._grab
imgs = []


def grab(m, n, t):
    a, px = orig_grab(m, n, t)
    if n == 1024:
        imgs.append((a.astype(np.float32), px, t))
    return a, px


def coadd(frames):
    big, sh = orig_coadd(frames)
    cap['big'] = big.astype(np.float32)
    cap['frames_med'] = [float(np.median(f)) for f in frames]
    return big, sh


mod._grab = grab
mod._coadd = coadd

sk = bench()
for seed in [int(s) for s in sys.argv[1:]]:
    with twin(slot=15) as port:
        m = sk.connect(port)
        params, truth = sk.prepare(m, 'find_particles', seed)
        print('params', params, 'truth', truth)
        imgs.clear()
        res = mod.run(m, **params)
        print({k: v for k, v in res.items() if k != 'positions_nm'})
        cx, cy = truth['centre_nm']
        ox, oy = truth['offset_nm']
        ps = K._particles('MgO_Au_ZnO_powder', cx + ox - 4000, cy + oy - 4000, cx + ox + 4000, cy + oy + 4000)
        print('n true particles (8um box)', len(ps))
        out = dict(seed=seed, params=params, truth=truth, res=res, ps=ps, imgs=imgs[:4], cap_frames_med=cap.get('frames_med'))
        pickle.dump(out, open(LAB + 'l3_seed%d.pkl' % seed, 'wb'))
        np.save(LAB + 'l3_big%d.npy' % seed, cap['big'])
        print('saved')

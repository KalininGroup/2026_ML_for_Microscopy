"""Run the loop-4 try0 skill on one seed, keep every in-window blob (before the size cut) and compare with the truth.
Development only (uses ground truth to find causes)."""
import sys, time, json, math, pickle, collections
sys.path.insert(0, 'external/repo')
import numpy as np
from factory.twin import twin, bench
from mlm3 import skills

B = '<repo>/results/factory_runs/1218-025155_find_particles_X6/'
LAB = B + 'lab/find_particles/'
src = open(B + 'loop4/find_particles/try0/skill.py').read()
src = src.replace("                        border=border))\n    return out, float(sig)",
                  "                        border=border, peak=float(dev[r0:r1, c0:c1][lab[r0:r1, c0:c1] == r.label].max() / sig), solidity=float(r.solidity)))\n    return out, float(sig)")
src = src.replace('out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"]))\n    return out, sm, sig',
                  'out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], peak=d["peak"], sol=d["solidity"]))\n    return out, sm, sig')
src = src.replace('u=0.75 * sm_t * px_t))', 'u=0.75 * sm_t * px_t, peak=det["peak"], sol=det["sol"]))')
src = src.replace("            found = kept\n","            found = kept\n            globals()['_DBG'] = [dict(f) for f in kept]\n")
ns = {'__name__': 'sk4'}
exec(compile(src, 'sk4', 'exec'), ns)
seed = int(sys.argv[1])
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, 'find_particles', seed)
    print('params', params, flush=True)
    t0 = time.time()
    out = ns['run'](m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, 'find_particles', params, truth, out)
    dbg = ns.get('_DBG', [])
    ox, oy = truth['offset_nm']
    cx, cy = truth['centre_nm']
    ps = skills._particles('MgO_Au_ZnO_powder', cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
    x0 = out['positions_nm'][0] if out['positions_nm'] else None
    pickle.dump(dict(dbg=dbg, ps=ps, truth=truth, params=params, det=det, info={k: v for k, v in out.items() if k != 'positions_nm'},
                     positions=out['positions_nm']), open(LAB + 'l5_blob_%d.pkl' % seed, 'wb'))
    print('seconds %.1f' % dt, 'ok', ok, det)
    print({k: v for k, v in out.items() if k in ('n_tiles_skipped', 'tile_quality', 'tile_peak_ratio', 'tile_dev_from_prediction_nm', 'n_detected', 'n_in_window', 'n_returned', 'noise_sigma')})

"""Loop6/try1: offline F1 of a skill on stored tiles with module-level overrides (development only).
usage: m6_eval.py <skill.py> <names comma sep> <override;override...>   override like  K_SIGMA=3.0,DEV_SIG=1.0 (several settings separated by ';')"""
import sys, pickle, math, importlib.util, time
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
names = sys.argv[2].split(',')
settings = sys.argv[3].split(';') if len(sys.argv) > 3 else ['']
DATA = {}
for name in names:
    D = pickle.load(open(LAB + name + '.pkl', 'rb'))
    DATA[name] = D
for st in settings:
    for kv in [s for s in st.split(',') if s]:
        k, v = kv.split('=')
        setattr(mod, k, float(v)) if k not in ('CC','RA') else None
    kv = dict(x.split('=') for x in st.split(',') if x)
    mod._detect.__defaults__ = (None, 11.7, float(kv.get('CC', 26.4)), -2.5, float(kv.get('RA', 1.9)))
    out = []
    for name in names:
        D = DATA[name]; tr = D['truth']; par = D['params']
        tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
        x0, y0 = D['x0y0']
        t0 = time.time()
        res = mod._analyse(tiles, D['px'], 1024, x0, y0, par['size_nm'], par['aspect'], False)
        dt = time.time() - t0
        ps = [p for p in tr if par['size_nm'][0] <= p['d'] <= par['size_nm'][1] and par['aspect'][0] <= p['a'] <= par['aspect'][1]
              and abs(p['x'] - x0 * 1e9) < 3000 and abs(p['y'] - y0 * 1e9) < 3000]
        found = [tuple(v) for v in res.get('positions_nm', [])]
        used = set(); tp = 0
        for (x, y) in found:
            for i, p in enumerate(ps):
                if i not in used and math.hypot(p['x'] - x, p['y'] - y) <= 0.5 * p['d'] + 5:
                    used.add(i); tp += 1; break
        prec = tp / len(found) if found else 0.0; rec = tp / len(ps) if ps else 1.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.append('%s %s%s T%d F%d M%d P%.2f R%.2f F1 %.3f (%.0fs)' % (name, par['size_nm'], par['aspect'], len(ps), len(found), tp, prec, rec, f1, dt))
    print('[%s]' % st)
    for o in out:
        print('   ', o)

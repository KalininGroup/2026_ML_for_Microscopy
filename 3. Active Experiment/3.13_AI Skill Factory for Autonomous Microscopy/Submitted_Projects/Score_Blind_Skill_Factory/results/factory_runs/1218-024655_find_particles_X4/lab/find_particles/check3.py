"""Check of the written try3 skill: offline on saved tiles (mode off) or live on the twin (mode live)."""
import importlib.util, math, pickle, sys, time
import numpy as np
sys.path.insert(0, 'external/repo')
from mlm3 import skills as sk

B = 'results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/'
SK = 'results/factory_runs/1218-024655_find_particles_X4/loop6/find_particles/try3/skill.py'
spec = importlib.util.spec_from_file_location("skill_try3", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
mode, seed = sys.argv[1], int(sys.argv[2])

if mode == 'off':
    import pickle
    d = pickle.load(open(B + 'exp2_seed%d.pkl' % seed, 'rb'))
    par = d['params']
    ps = [p for p in d['allp'] if par['size_nm'][0] <= p['equivalent_diameter_nm'] <= par['size_nm'][1]
          and par['aspect'][0] <= sk._aspect(p) <= par['aspect'][1]]
    tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d['tiles']]
    x0, y0 = d['x0y0']
    t0 = time.time()
    res = mod._analyse(tiles, d['px'], 1024, x0, y0, par['size_nm'], par['aspect'], d['x_cal'].astype(np.float64), 3.3, 1.0, [], False)
    found = [(v[0] + d['ox'], v[1] + d['oy']) for v in res['positions_nm']]
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p['x_nm'] - x, p['y_nm'] - y) <= 0.5 * p['equivalent_diameter_nm'] + 5:
                used.add(i); tp += 1; break
    print('OFFLINE seed', seed, par, 'true', len(ps), 'found', len(found), 'matched', tp, 'F1 %.3f' % (2 * tp / (len(found) + len(ps))),
          'cuts', res['n_detected'], '%.1fs' % (time.time() - t0))
else:
    from factory.twin import twin, bench
    skb = bench()
    with twin(slot=19) as port:
        m = skb.connect(port)
        params, truth = skb.prepare(m, 'find_particles', seed)
        before = skb.metrics(m)
        t0 = time.time()
        res = mod.run(m, **params)
        sec = time.time() - t0
        after = skb.metrics(m)
        ok, det = skb.check(m, 'find_particles', params, truth, res)
        print('LIVE seed', seed, params, ok, det, '%.1fs' % sec, 'images', res.get('n_images'))
        print(' restored:', res.get('restored'), '| not_restored:', res.get('not_restored'), '| notes:', res.get('notes'))
        print(' neck_cut_blobs', res.get('neck_cut_blobs'), 'tested', res.get('non_convex_blobs_tested'), 'halo', res.get('halo_nm_on_diameter'),
              'measured', res.get('halo_measured'), 'timings', res.get('timings'))
        print(' defocus before/after', before['defocus_nm'], after['defocus_nm'], '| low_conf:', res.get('low_confidence'))

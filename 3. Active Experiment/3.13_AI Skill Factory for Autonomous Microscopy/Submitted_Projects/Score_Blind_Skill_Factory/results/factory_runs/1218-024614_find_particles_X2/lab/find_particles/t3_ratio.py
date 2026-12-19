"""est/true size and aspect of detections by true shape (solid vs weak), plus F1; usage: t3_ratio.py skill.py"""
import pickle, math, importlib.util, sys
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk3', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
for a in sys.argv[2:]:
    if '=' in a:
        k, v = a.split('='); setattr(mod, k, float(v))
for seed in [int(a) for a in sys.argv[2:] if '=' not in a] or (273, 189):
    D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); P = D['params']; tr = D['truth']
    tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
    x0, y0 = D['x0y0']
    res = mod._analyse(tiles, D['px'], 1024, x0, y0, P['size_nm'], P['aspect'], debug=True)
    det = np.array(res['detections'])
    pos = np.array(res['positions_nm'])
    tx = np.array([t['x'] for t in tr]); ty = np.array([t['y'] for t in tr]); td = np.array([float(t['d']) for t in tr])
    ta = np.array([float(t['a']) for t in tr]); tsh = np.array([t['shape'] for t in tr])
    wm = (td >= P['size_nm'][0]) & (td <= P['size_nm'][1]) & (ta >= P['aspect'][0]) & (ta <= P['aspect'][1])
    used = set(); tp = 0
    for p in pos:
        for i in np.argsort(np.hypot(tx - p[0], ty - p[1]))[:3]:
            if wm[i] and i not in used and math.hypot(tx[i] - p[0], ty[i] - p[1]) <= 0.5 * td[i] + 5:
                used.add(i); tp += 1; break
    pr = tp / max(len(pos), 1); rc = tp / wm.sum()
    print('seed %d wanted %d found %d matched %d P %.2f R %.2f F1 %.3f' % (seed, wm.sum(), len(pos), tp, pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)))
    rows = {}
    for d in det:
        dist = np.hypot(tx - d[0], ty - d[1]); i = int(np.argmin(dist))
        if dist[i] > 0.5 * td[i] + 5:
            rows.setdefault('nomatch', []).append((d[2], d[3])); continue
        key = ('solid' if len(d) > 9 and d[9] > 0.5 else 'weak') + ':' + tsh[i]
        rows.setdefault(key, []).append((d[2] / td[i], d[3] / ta[i], td[i]))
    for k, v in sorted(rows.items()):
        v = np.array(v)
        if k == 'nomatch':
            print('  %-14s n %4d' % (k, len(v))); continue
        print('  %-14s n %4d  eqd_est/true med %.2f p10 %.2f p90 %.2f | asp est/true med %.2f p10 %.2f p90 %.2f' % (
            k, len(v), np.median(v[:, 0]), np.percentile(v[:, 0], 10), np.percentile(v[:, 0], 90),
            np.median(v[:, 1]), np.percentile(v[:, 1], 10), np.percentile(v[:, 1], 90)))

"""confusion of try2 _analyse on stored seeds: for each wanted truth, found?/cut?; for each returned, what is it?"""
import pickle, math, importlib.util, sys
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
path = sys.argv[1] if len(sys.argv) > 1 else 'results/factory_runs/1218-024614_find_particles_X2/loop2/find_particles/try2/skill.py'
spec = importlib.util.spec_from_file_location('sk2', path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
for seed in (273, 189):
    D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); P = D['params']; tr = D['truth']
    tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
    x0, y0 = D['x0y0']
    res = mod._analyse(tiles, D['px'], 1024, x0, y0, P['size_nm'], P['aspect'], debug=True)
    det = np.array(res['detections'])  # x, y, eqd, a, de, dA, L, W, dark
    pos = np.array(res['positions_nm'])
    tx = np.array([t['x'] for t in tr]); ty = np.array([t['y'] for t in tr]); td = np.array([float(t['d']) for t in tr])
    ta = np.array([float(t['a']) for t in tr]); tsh = np.array([t['shape'] for t in tr])
    wmask = (td >= P['size_nm'][0]) & (td <= P['size_nm'][1]) & (ta >= P['aspect'][0]) & (ta <= P['aspect'][1])
    print('seed', seed, 'wanted', wmask.sum(), 'returned', len(pos), 'detected', len(det))
    # returned -> nearest truth
    cnt = {}
    for p in pos:
        dist = np.hypot(tx - p[0], ty - p[1]); i = int(np.argmin(dist))
        ok = dist[i] <= 0.5 * td[i] + 5
        key = ('wanted' if wmask[i] else 'unwanted:%s' % tsh[i]) if ok else 'nomatch'
        cnt[key] = cnt.get(key, 0) + 1
    print(' returned ->', cnt)
    # unwanted rods matched: size ratio
    sizes = []
    for p in pos:
        dist = np.hypot(tx - p[0], ty - p[1]); i = int(np.argmin(dist))
        if dist[i] <= 0.5 * td[i] + 5 and not wmask[i] and tsh[i] == 'rod':
            sizes.append(td[i])
    print(' unwanted rod d returned: min/med/max', np.min(sizes) if sizes else None, np.median(sizes) if sizes else None, np.max(sizes) if sizes else None, len(sizes))
    # wanted -> detection status
    st = {'returned': 0, 'det_cut': 0, 'none': 0}
    rows = []
    for i in np.nonzero(wmask)[0]:
        dd = np.hypot(det[:, 0] - tx[i], det[:, 1] - ty[i]); j = int(np.argmin(dd))
        if dd[j] > 0.5 * td[i] + 5:
            st['none'] += 1; rows.append((td[i], 'none', 0, 0, 0)); continue
        dp = np.hypot(pos[:, 0] - tx[i], pos[:, 1] - ty[i]).min() if len(pos) else 1e9
        if dp <= 0.5 * td[i] + 5:
            st['returned'] += 1; rows.append((td[i], 'ret', det[j, 2], det[j, 3], det[j, 8]))
        else:
            st['det_cut'] += 1; rows.append((td[i], 'cut', det[j, 2], det[j, 3], det[j, 8]))
    print(' wanted ->', st)
    cut = [r for r in rows if r[1] == 'cut']
    print('  cut: true d, est eqd, est asp (first 25):', [(round(r[0], 1), round(r[2], 1), round(r[3], 1)) for r in cut[:25]])
    nn = [r for r in rows if r[1] == 'none']
    print('  none: true d', sorted([round(r[0], 1) for r in nn])[:40])
    # est eqd / true d for returned
    ret = [r for r in rows if r[1] == 'ret']
    print('  ret: est/true d median', np.median([r[2] / r[0] for r in ret]), 'spread p10 p90', np.percentile([r[2] / r[0] for r in ret], [10, 90]))

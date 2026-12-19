import pickle, math, importlib.util, sys
import numpy as np

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SKILL = "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
px = 2.93603396
for seed in [int(s) for s in sys.argv[1:]]:
    t = np.load(LAB + 'e3_seed%d_tiles.npz' % seed)['tiles'].astype(float)
    info = pickle.load(open(LAB + 'e3_seed%d_info.pkl' % seed, 'rb'))
    seq = list(t)
    mod._grab = lambda m, n=None, tt=None: (seq.pop(0), px)
    inf = {}
    tiles, C, px_, M, n, ainfo = mod._acquire(None, lambda dx, dy: None, inf)
    print('seed', seed, 'angle', ainfo['axes_angle_deg'], 'longfit', ainfo.get('axes_angle_deg_longfit'), 'reg q', ainfo['reg_quality'], 'ok', ainfo['reg_ok'])
    valid = [True] + [bool(v) for v in ainfo['reg_ok']]
    cx, cy = info['truth']['centre_nm']
    bx = np.array([p['x'] for p in info['particles']]); by = np.array([p['y'] for p in info['particles']])
    Minv0 = np.linalg.inv(M)
    for k in range(len(tiles)):
        dets, sg = mod._detect(tiles[k])
        hit = tot = 0
        for d in dets:
            if d['border'] or d['depth'] < 8 * sg:
                continue
            q = np.array([d['row'] - (n - 1) / 2, d['col'] - (n - 1) / 2]) + C[k]
            w = px_ * (Minv0 @ q)
            tot += 1
            hit += int(np.min(np.hypot(bx - cx - w[0], by - cy - w[1])) < 12)
        print('   tile', k, 'valid', valid[k], 'coherence %.2f (%d/%d)' % (hit / max(tot, 1), hit, tot))
    found, sigs = mod._collect(tiles, C, valid, px_, M, n)
    cx, cy = info['truth']['centre_nm']
    parts = info['particles']
    prm = info['params']
    size_nm, aspect = prm['size_nm'], prm['aspect']
    elong = aspect[0] >= 2.0
    lo_d = (0.65 if elong else 0.85) * size_nm[0]
    hi_d = (1.5 if elong else 1.15) * size_nm[1]
    lo_a, hi_a = 0.7 * aspect[0], 1.3 * aspect[1]
    ret = [(cx + f['x'], cy + f['y']) for f in found if abs(f['x']) <= 3000 and abs(f['y']) <= 3000 and lo_d <= f['deq'] <= hi_d and lo_a <= f['asp'] <= hi_a]
    want = [p for p in parts if abs(p['x'] - cx) <= 3000 and abs(p['y'] - cy) <= 3000 and size_nm[0] <= p['deq'] <= size_nm[1] and aspect[0] <= p['asp'] <= aspect[1]]
    used, tp = set(), 0
    for x, y in ret:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p['x'] - x, p['y'] - y) <= 0.5 * p['deq'] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(ret) if ret else 0.0
    rec = tp / len(want) if want else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print('   request', prm, 'want', len(want), 'ret', len(ret), 'tp', tp, 'P %.2f R %.2f F1 %.2f' % (prec, rec, f1), 'n found', len(found))

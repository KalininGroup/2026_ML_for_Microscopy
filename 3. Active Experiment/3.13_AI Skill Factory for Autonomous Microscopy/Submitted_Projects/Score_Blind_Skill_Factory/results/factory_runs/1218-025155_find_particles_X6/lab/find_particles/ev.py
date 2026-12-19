import pickle, math, importlib.util, sys, time
import numpy as np

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SKILL = sys.argv[1] if len(sys.argv) > 1 else "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
px = 2.936
TH = math.radians(6.3)
M = np.array([[math.cos(TH), -math.sin(TH)], [math.sin(TH), math.cos(TH)]])

data = []
d = pickle.load(open(LAB + 'e2_seed354.pkl', 'rb'))
r0 = d['recs'][0]
cx, cy = r0['last']['centre_nm']
parts = [dict(x=p['x_nm'], y=p['y_nm'], deq=p['equivalent_diameter_nm'], asp=(p['size_nm']['L'] / p['size_nm']['d'] if 'L' in p['size_nm'] else 1.0), shape=p['shape'])
         for p in r0['last']['objects']['particles']]
data.append(('354', r0['img'].astype(float), parts, cx, cy))
for seed in (12, 1, 22):
    t = np.load(LAB + 'seed%d_tiles.npz' % seed)['tiles'].astype(float)
    info = pickle.load(open(LAB + 'seed%d_info.pkl' % seed, 'rb'))
    cx, cy = info['truth']['centre_nm']
    parts = [dict(x=p['x'], y=p['y'], deq=float(p['deq']), asp=float(p['asp']), shape=p['shape']) for p in info['particles']]
    data.append((str(seed), t[0], parts, cx, cy))

REQ = [((lo, 3 * lo), asp) for lo in (10, 20, 40) for asp in ((1.0, 1.6), (3.0, 50.0))]
tot = {r: [0, 0, 0] for r in REQ}
for name, a, parts, cx, cy in data:
    n = a.shape[0]
    t0 = time.time()
    dets, sig = mod._detect(a)
    dets = [x for x in dets if not x['border']]
    ctr = (n - 1) / 2
    Minv = np.linalg.inv(M)
    pos = []
    for x in dets:
        w = px * (Minv @ np.array([x['row'] - ctr, x['col'] - ctr]))
        deq, asp = mod._size_aspect(x, px)
        pos.append((w[0] + cx, w[1] + cy, deq, asp))
    # truth inside tile
    tr = []
    for p in parts:
        q = M @ np.array([p['x'] - cx, p['y'] - cy]) / px + ctr
        if 30 <= q[0] < n - 30 and 30 <= q[1] < n - 30:
            tr.append(p)
    print('tile', name, 'sig %.4f' % sig, 'n det', len(dets), 'n true in tile', len(tr), 'time %.1f' % (time.time() - t0))
    # any-detection recall by true size class
    for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 1e9)):
        cls = [p for p in tr if lo <= p['deq'] < hi]
        hit = 0
        for p in cls:
            if any(math.hypot(p['x'] - x, p['y'] - y) <= 0.5 * p['deq'] + 5 for x, y, _, _ in pos):
                hit += 1
        print('   true deq %3d-%3s: n %3d detected(any) %3d' % (lo, hi if hi < 1e8 else 'inf', len(cls), hit))
    for r in REQ:
        (slo, shi), (alo, ahi) = r
        want = [p for p in tr if slo <= p['deq'] <= shi and alo <= p['asp'] <= ahi]
        ret = [(x, y) for x, y, deq, asp in pos if 0.85 * slo <= deq <= 1.15 * shi and 0.7 * alo <= asp <= 1.3 * ahi]
        used, tp = set(), 0
        for x, y in ret:
            for i, p in enumerate(want):
                if i not in used and math.hypot(p['x'] - x, p['y'] - y) <= 0.5 * p['deq'] + 5:
                    used.add(i); tp += 1
                    break
        tot[r][0] += tp; tot[r][1] += len(ret); tot[r][2] += len(want)
        prec = tp / len(ret) if ret else 0.0
        rec = tp / len(want) if want else 1.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        print('   req', r, 'want', len(want), 'ret', len(ret), 'tp', tp, 'P %.2f R %.2f F1 %.2f' % (prec, rec, f1))
print('TOTAL')
for r, (tp, nr, nw) in tot.items():
    prec = tp / nr if nr else 0.0
    rec = tp / nw if nw else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print(r, 'want', nw, 'ret', nr, 'tp', tp, 'P %.2f R %.2f F1 %.2f' % (prec, rec, f1))

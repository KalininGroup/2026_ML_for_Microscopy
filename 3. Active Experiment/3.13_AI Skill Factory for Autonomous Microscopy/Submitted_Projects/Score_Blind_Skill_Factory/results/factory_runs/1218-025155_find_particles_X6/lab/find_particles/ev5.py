import pickle, math, importlib.util, sys
import numpy as np

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
spec = importlib.util.spec_from_file_location("skill_try", "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
px = 2.936
TH = math.radians(6.3)
M = np.array([[math.cos(TH), -math.sin(TH)], [math.sin(TH), math.cos(TH)]])
Minv = np.linalg.inv(M)
DATA = []
for seed in (354, 12):
    t = np.load(LAB + 'e3_seed%d_tiles.npz' % seed)['tiles'].astype(float)
    info = pickle.load(open(LAB + 'e3_seed%d_info.pkl' % seed, 'rb'))
    cx, cy = info['truth']['centre_nm']
    DATA.append((t[0], info['particles'], cx, cy))
PAR = [tuple(float(v) for v in s.split(',')) for s in sys.argv[1:]] or [(0.5, 100), (0.25, 100), (0.5, 75), (0.3, 75)]
for frac, pct in PAR:
    print("=== frac", frac, "pct", pct)
    rows = []
    for a, parts, cx, cy in DATA:
        n = a.shape[0]
        ctr = (n - 1) / 2
        dets, sig = mod._detect(a, frac=frac, pct=100, close=int(pct))
        for d in dets:
            if d['border']:
                continue
            w = px * (Minv @ np.array([d['row'] - ctr, d['col'] - ctr]))
            wx, wy = w[0] + cx, w[1] + cy
            best, bd = None, 1e9
            for p in parts:
                dd = math.hypot(p['x'] - wx, p['y'] - wy)
                if dd < bd:
                    best, bd = p, dd
            if bd <= 0.5 * best['deq'] + 5:
                deq, asp = mod._size_aspect(d, px)
                rows.append((['cube', 'sphere', 'rod'].index(best['shape']), best['deq'], best['asp'], deq, asp, d['depth'] / sig))
    rows = np.array(rows, dtype=float)
    for si, shape in enumerate(['cube', 'sphere', 'rod']):
        for lo, hi in ((0, 15), (15, 30), (30, 60), (60, 200)):
            s = rows[(rows[:, 0] == si) & (rows[:, 1] >= lo) & (rows[:, 1] < hi)]
            if len(s) < 3:
                continue
            print('%6s true deq %3d-%3d n %3d  est/true deq pct25/50/75 %s   est asp pct25/50/75 %s (true %.1f)' % (
                shape, lo, hi, len(s), np.round(np.percentile(s[:, 3] / s[:, 1], [25, 50, 75]), 2),
                np.round(np.percentile(s[:, 4], [25, 50, 75]), 2), np.median(s[:, 2])))

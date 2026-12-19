import pickle, math, importlib.util, sys
import numpy as np

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
spec = importlib.util.spec_from_file_location("skill_try", "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
px = 2.936
for seed in [int(s) for s in sys.argv[1:]]:
    t = np.load(LAB + 'e3_seed%d_tiles.npz' % seed)['tiles'].astype(float)
    t = np.concatenate([t[:1], t[3:]])
    info = pickle.load(open(LAB + 'e3_seed%d_info.pkl' % seed, 'rb'))
    out = info['out']
    cx, cy = info['truth']['centre_nm']
    parts = info['particles']
    C = [np.array(c) for c in out['tile_centres_px']]
    th = math.radians(out['axes_angle_deg'])
    th_true = math.radians(6.3)
    n = t.shape[1]
    ctr = (n - 1) / 2
    print('seed', seed, 'n tiles', t.shape[0], 'skill angle', out['axes_angle_deg'], 'reg ok', out['reg_ok'])
    big = [p for p in parts if p['deq'] > 25]
    bx = np.array([p['x'] for p in big]); by = np.array([p['y'] for p in big])
    for k in range(t.shape[0]):
        dets, sig = mod._detect(t[k])
        res = []
        for d in dets:
            if d['border'] or d['depth'] < 8 * sig:
                continue
            q = np.array([d['row'] - ctr, d['col'] - ctr]) + C[k]
            for tag, ang in (('skill', th), ('true6.3', th_true)):
                M = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
                w = px * (np.linalg.inv(M) @ q)
                wx, wy = w[0] + cx, w[1] + cy
                j = int(np.argmin(np.hypot(bx - wx, by - wy)))
                dd = math.hypot(bx[j] - wx, by[j] - wy)
                if dd < 120:
                    res.append((tag, bx[j] - wx, by[j] - wy))
        for tag in ('skill', 'true6.3'):
            r = np.array([(a, b) for tg, a, b in res if tg == tag])
            if len(r):
                print('   tile', k, tag, 'n', len(r), 'median offset truth-det (nm) %.1f %.1f' % (np.median(r[:, 0]), np.median(r[:, 1])),
                      'frac within 20nm of median %.2f' % np.mean(np.hypot(r[:, 0] - np.median(r[:, 0]), r[:, 1] - np.median(r[:, 1])) < 20))

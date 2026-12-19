import importlib.util, pickle, sys, math
import numpy as np

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SKILL = "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
px = 2.936
for seed in (12, 1, 22):
    t = np.load(LAB + 'seed%d_tiles.npz' % seed)['tiles'].astype(float)
    info = pickle.load(open(LAB + 'seed%d_info.pkl' % seed, 'rb'))
    cx, cy = info['truth']['centre_nm']
    n = t.shape[1]
    ref_b = mod._band(t[0])
    cal = 0.33 * n * px
    P = np.zeros((2, 2))
    for j in (0, 1):
        d, q = mod._axes_shift(ref_b, mod._band(t[1 + j]), half=180)
        P[:, j] = d / cal
    U = P / math.sqrt(abs(np.linalg.det(P)))
    Uinv = np.linalg.inv(U)
    own, sigs = mod._detect_all([t[0]], [np.zeros(2)], px, Uinv, n)
    big = [p for p in info['particles'] if p['deq'] > 30]
    print('seed', seed, 'scan', info['intensity_scan'], 'offset', info['truth']['offset_nm'])
    for f in own:
        best = min(big, key=lambda p: math.hypot(f['x'] - (p['x'] - cx), f['y'] - (p['y'] - cy)))
        dv = (f['x'] - (best['x'] - cx), f['y'] - (best['y'] - cy))
        print('   det deq %.0f dproj %.0f asp %.2f at (%.0f,%.0f)  nearest big truth deq %.0f %s  diff (%.1f, %.1f) dist %.1f' % (
            f['deq'], f['dproj'], f['asp'], f['x'], f['y'], best['deq'], best['shape'], dv[0], dv[1], math.hypot(*dv)))

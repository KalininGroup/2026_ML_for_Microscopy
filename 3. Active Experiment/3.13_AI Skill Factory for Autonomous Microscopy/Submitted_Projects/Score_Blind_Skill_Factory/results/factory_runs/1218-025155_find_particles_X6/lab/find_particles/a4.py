import pickle, math, importlib.util
import numpy as np
from scipy import ndimage as ndi

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SKILL = "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
px = 2.936


def fit(a, parts, cx, cy):
    n = a.shape[0]
    f = a / ndi.gaussian_filter(a, 40)
    dev = 1 - ndi.gaussian_filter(f, 1.5)
    big = [p for p in parts if p['deq'] > 30 and math.hypot(p['x'] - cx, p['y'] - cy) < 1300]
    res = []
    for mir in (1, -1):
        for th in np.arange(-180, 180, 0.5):
            c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
            vals = []
            for p in big:
                dx, dy = p['x'] - cx, p['y'] - cy
                u = c * dx - s * dy
                v = (s * dx + c * dy) * mir
                r, q = u / px + (n - 1) / 2, v / px + (n - 1) / 2
                ri, qi = int(round(r)), int(round(q))
                if 3 <= ri < n - 3 and 3 <= qi < n - 3:
                    vals.append(dev[ri - 2:ri + 3, qi - 2:qi + 3].mean())
            res.append((float(np.mean(vals)), mir, float(th)))
    res.sort(reverse=True)
    return res[:3], float(np.median([r[0] for r in res]))


for seed in (12, 1, 22):
    t = np.load(LAB + 'seed%d_tiles.npz' % seed)['tiles'].astype(float)
    info = pickle.load(open(LAB + 'seed%d_info.pkl' % seed, 'rb'))
    cx, cy = info['truth']['centre_nm']
    top, med = fit(t[0], info['particles'], cx, cy)
    print('seed', seed, 'truth fit', top, 'median', med)
    n = t.shape[1]
    ref_b = mod._band(t[0])
    cal = 0.2 * n * px
    P = np.zeros((2, 2))
    for j in (0, 1):
        d, q = mod._axes_shift(ref_b, mod._band(t[1 + j]), half=200)
        P[:, j] = d / cal
        print('   move', j, 'shift px', d, 'q', round(q, 2))
    print('   P', P.tolist(), 'scales', np.linalg.norm(P[:, 0]) * px, np.linalg.norm(P[:, 1]) * px)
    # image displacement (u,v) = -(feature) ... sign: img[r+d]~ref[r]: d is the feature displacement
    ang_x = math.degrees(math.atan2(P[1, 0], P[0, 0]))
    ang_y = math.degrees(math.atan2(-P[0, 1], P[1, 1]))
    U = mod._orthogonal(P)
    print('   x-axis angle', ang_x, 'y-axis angle', ang_y, 'polar angle', math.degrees(math.atan2(U[1, 0], U[0, 0])), 'det U', np.linalg.det(U))

"""Loop6/try1: single-tile F1 on the saved start-tile images of seed 249 at different defocus / exposure (development only)."""
import sys, importlib.util, math, pickle
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk6', LAB + '../../loop6/find_particles/try1/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = pickle.load(open(LAB + 'm6seed249.pkl', 'rb')); tr = D['truth']; x0, y0 = D['x0y0']; px = D['px']; pxn = px * 1e9
M = np.array([[0.99410, -0.10845], [0.10845, 0.99410]])
Rimg = M.T
n = 1024
def want_in_tile(lo, hi, alo, ahi):
    out = []
    for p in tr:
        if lo <= p['d'] <= hi and alo <= p['a'] <= ahi:
            rc = np.array([p['x'] - x0 * 1e9, p['y'] - y0 * 1e9]) @ M.T / pxn + (n - 1) / 2
            if 10 < rc[0] < n - 11 and 10 < rc[1] < n - 11:
                out.append((rc, p['d']))
    return out
for fn in sys.argv[1:]:
    x = np.load(LAB + fn).astype(np.float64)
    dets = mod._detect(x, px)
    ring_t = [d[6] for d in dets if d[8] > mod.RING_MIN_AREA_PX and d[7] > mod.RING_MIN_FRAC]
    t_pop = float(np.median(ring_t)) if len(ring_t) >= 8 else None
    for (lo, hi, alo, ahi) in ((40, 120, 1.0, 1.6),):
        ws = want_in_tile(lo, hi, alo, ahi)
        found = []
        for d in dets:
            r, c = d[0], d[1]
            if min(r, c, n - 1 - r, n - 1 - c) < 10:
                continue
            ca = mod._classify(d[2], d[3], d[4], d[5], t_pop or 0.0, t_pop is not None, pxn, d[7], d[6])
            if ca is None:
                continue
            eqd, a, e_lo, e_hi, a_lo, a_hi = ca
            if e_hi >= lo and e_lo <= hi and a_hi >= alo and a_lo <= ahi:
                found.append((r, c))
        used = set(); tp = 0
        for (r, c) in found:
            for i, (rc, dd) in enumerate(ws):
                if i not in used and math.hypot(rc[0] - r, rc[1] - c) * pxn <= 0.5 * dd + 5:
                    used.add(i); tp += 1; break
        P = tp / len(found) if found else 0; R = tp / len(ws)
        print('%-22s t_pop %s ring bodies %3d  wanted %2d found %3d matched %2d  P %.2f R %.2f F1 %.3f' % (
            fn, ('%.1f' % t_pop) if t_pop else None, len(ring_t), len(ws), len(found), tp, P, R, 2 * P * R / (P + R + 1e-9)))

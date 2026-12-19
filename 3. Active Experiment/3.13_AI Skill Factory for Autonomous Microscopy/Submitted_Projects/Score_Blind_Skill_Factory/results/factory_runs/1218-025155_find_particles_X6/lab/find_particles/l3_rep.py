import sys, importlib.util, pickle, math
import numpy as np
LAB = '<repo>/results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SK = '<repo>/results/factory_runs/1218-025155_find_particles_X6/loop3/find_particles/try0/skill.py'
spec = importlib.util.spec_from_file_location('s0', SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
V = {0: (5.0, 2.5, 4.0, 0.35), 1: (5.0, 2.0, 3.5, 0.35), 2: (6.0, 2.0, 3.5, 0.40), 3: (4.0, 2.5, 4.0, 0.40)}
sm, klo, khi, frac = V[int(sys.argv[1])]
d = pickle.load(open(LAB + 'l3_seed291.pkl', 'rb'))
big = np.load(LAB + 'l3_big291.npy').astype(float)
res = d['res']; ps = d['ps']; truth = d['truth']; par = d['params']
px = res['pixel_nm']
th = math.radians(res['axes_angle_deg'])
M = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
ox, oy = truth['offset_nm']; cx, cy = truth['centre_nm']
cb = (np.array([511.5, 511.5]) + np.array(res['register_shift_ref_px'])) / (px / res['pixel_ref_nm'])
dets, sig = mod._detect(big, k_lo=klo, k_hi=khi, smooth=sm, frac=frac)
Minv = np.linalg.inv(M)
want = [p for p in ps if abs(p['x_nm'] - ox - cx) < 3000 and abs(p['y_nm'] - oy - cy) < 3000
        and par['size_nm'][0] <= p['equivalent_diameter_nm'] <= par['size_nm'][1]
        and (p['size_nm']['L'] / p['size_nm']['d'] if 'L' in p['size_nm'] else 1.0) <= 1.6]
found = []
for dt in dets:
    if dt['border']:
        continue
    deq, asp = mod._size_aspect(dt, px, sm, frac)
    w = px * (Minv @ (np.array([dt['row'], dt['col']]) - cb))
    found.append((w[0], w[1], deq, asp))
print('variant', sys.argv[1], (sm, klo, khi, frac), 'detections', len(found), 'wanted', len(want))
for lo_m, hi_m, amax in ((0.6, 1.1, 2.0), (0.5, 1.2, 2.0), (0.75, 1.0, 1.6)):
    sel = []
    for x, y, deq, asp in found:
        u = 0.75 * sm * px
        if abs(x) <= 3000 and abs(y) <= 3000 and (deq + u) >= par['size_nm'][0] * lo_m / 0.6 * 0.6 and deq - u <= par['size_nm'][1] and asp <= amax and deq + u >= par['size_nm'][0]:
            sel.append((x, y))
    used = set(); tp = 0
    for x, y in sel:
        for i, p in enumerate(want):
            if i in used:
                continue
            if math.hypot(p['x_nm'] - ox - cx - x, p['y_nm'] - oy - cy - y) <= 0.5 * p['equivalent_diameter_nm'] + 5:
                used.add(i); tp += 1; break
    prec = tp / max(len(sel), 1); rec = tp / max(len(want), 1)
    print('  amax', amax, 'returned', len(sel), 'tp', tp, 'prec', round(prec, 2), 'rec', round(rec, 2), 'F1', round(2 * prec * rec / max(prec + rec, 1e-9), 3))
    break

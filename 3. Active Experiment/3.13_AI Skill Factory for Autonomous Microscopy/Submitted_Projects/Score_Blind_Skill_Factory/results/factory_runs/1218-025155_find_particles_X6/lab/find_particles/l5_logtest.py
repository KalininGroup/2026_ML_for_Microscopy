import sys, math, pickle, time, importlib.util
import numpy as np
from scipy.spatial import cKDTree
B = 'results/factory_runs/1218-025155_find_particles_X6/'
LAB = B + 'lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk5', B + 'loop4/find_particles/try1/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = 291
d = pickle.load(open(LAB + 'l4_dose_%d.pkl' % seed, 'rb'))
d0 = pickle.load(open(LAB + 'l3_seed%d.pkl' % seed, 'rb'))
th = math.radians(d0['res']['axes_angle_deg'])
M = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
ox, oy = d['truth']['offset_nm']; cx, cy = d['truth']['centre_nm']
ps = d['ps']
n = 2048
a, px, t = d['out'][n]
a = a.astype(float)
def asp(p):
    s = p['size_nm']; return s['L'] / max(s.get('d', 1.0), 1e-6) if 'L' in s else 1.0
P, keep = [], []
for p in ps:
    w = np.array([p['x_nm'] - ox - cx, p['y_nm'] - oy - cy])
    pix = (n - 1) / 2.0 + M @ w / px
    if 100 < pix[0] < n - 100 and 100 < pix[1] < n - 100:
        P.append(pix * px); keep.append(p)
P = np.array(P)
for (lo, hi, al, ah) in ((40, 120, 1, 1.6), (10, 30, 1, 1.6), (20, 60, 1, 1.6)):
    t0 = time.time()
    bl, nz = mod._log_blobs(a, px, lo, hi)
    dt = time.time() - t0
    bl = [b for b in bl if 100 < b['row'] < n - 100 and 100 < b['col'] < n - 100]
    B_ = np.array([[b['row'] * px, b['col'] * px] for b in bl])
    sel = [b for b in bl if lo / 1.08 <= b['deq'] <= hi * 1.08 and b['asp'] <= min(2.0, 1.3 * ah)]
    W = [p for p in keep if lo <= p['equivalent_diameter_nm'] <= hi and al <= asp(p) <= ah]
    Wp = np.array([[(( (p['x_nm'] - ox - cx), (p['y_nm'] - oy - cy)))] for p in W]).reshape(-1, 2)
    Wpix = np.array([((n - 1) / 2.0 + M @ np.array(w) / px) * px for w in Wp])
    tw = cKDTree(Wpix)
    tp = 0
    used = set()
    for b in sel:
        dist, i = tw.query([b['row'] * px, b['col'] * px])
        if dist <= 0.5 * W[i]['equivalent_diameter_nm'] + 5 and i not in used:
            used.add(i); tp += 1
    tb = cKDTree(B_)
    why = {'noblob': 0, 'size': 0, 'asp': 0, 'ok': 0}
    ests = []
    for k, p in enumerate(W):
        dist, i = tb.query(Wpix[k])
        if dist > 0.5 * p['equivalent_diameter_nm'] + 5:
            why['noblob'] += 1; continue
        b = bl[i]; ests.append((p['equivalent_diameter_nm'], b['deq'], b['asp'], b['z']))
        if not (lo / 1.08 <= b['deq'] <= hi * 1.08): why['size'] += 1
        elif b['asp'] > min(2.0, 1.3 * ah): why['asp'] += 1
        else: why['ok'] += 1
    print('   wanted fate', why, 'asp pct 25/50/75/90 of matched', np.percentile([e[2] for e in ests], [25, 50, 75, 90]).round(2) if ests else '-')
    prec = tp / max(len(sel), 1); rec = tp / max(len(W), 1)
    print('req', lo, hi, 'time %.1f s' % dt, 'blobs', len(bl), 'selected', len(sel), 'wanted in tile', len(W), 'tp', tp, 'prec %.2f rec %.2f f1 %.2f' % (prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)))

import importlib.util, pickle, sys, math
import numpy as np
from scipy import ndimage as ndi

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SKILL = "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for seed in [int(s) for s in sys.argv[1:]] or [12, 1, 22]:
    t = np.load(LAB + 'seed%d_tiles.npz' % seed)['tiles'].astype(float)
    info = pickle.load(open(LAB + 'seed%d_info.pkl' % seed, 'rb'))
    params = info['params']
    cx, cy = info['truth']['centre_nm']
    n = t.shape[1]
    ref_b = mod._band(t[0])
    px = 2.936
    cal = 0.33 * n * px
    P = np.zeros((2, 2))
    for j in (0, 1):
        d, q = mod._axes_shift(ref_b, mod._band(t[1 + j]), half=180); P[:, j] = d / cal; print('cal q', round(q, 2), np.round(d, 1))
    det = abs(np.linalg.det(P))
    U = mod._orthogonal(P)
    print('seed', seed, params, 'P', np.round(P, 4).tolist(), 'scale', math.sqrt(det) * px)
    Uinv = np.linalg.inv(U)
    own, sigs = mod._detect_all([t[0]], [np.zeros(2)], px, Uinv, n)
    print('  n detected in ref tile', len(own), 'sigma', sigs)
    # truth in ref-tile (relative to the start centre)
    tp = []
    for p in info['particles']:
        rel = np.array([p['x'] - cx, p['y'] - cy])
        q = -U @ rel / px + (n - 1) / 2.0           # pixel (row, col) of the particle in the ref tile
        if 8 < q[0] < n - 8 and 8 < q[1] < n - 8:
            tp.append(dict(rel=rel, **{k: p[k] for k in ('pop', 'shape', 'size', 'deq', 'asp')}))
    print('  truth in ref tile', len(tp))
    # match detections to truth (nearest, within 0.5 d + 5)
    used = set()
    matches = []
    for f in sorted(own, key=lambda f: -f['area']):
        best, bd = None, 1e9
        for i, p in enumerate(tp):
            if i in used:
                continue
            dd = math.hypot(f['x'] - p['rel'][0], f['y'] - p['rel'][1])
            if dd < bd:
                best, bd = i, dd
        if best is not None and bd <= 0.5 * tp[best]['deq'] + 5:
            used.add(best)
            matches.append((f, tp[best], bd))
    print('  matched', len(matches), 'of detections', len(own), ' recall(all)', len(matches) / max(len(tp), 1))
    # recall by true size class
    for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 60), (60, 120), (120, 1e9)]:
        sel = [i for i, p in enumerate(tp) if lo <= p['deq'] < hi]
        hit = [i for i in sel if i in used]
        print('   deq %4s-%4s: truth %3d  detected %3d' % (lo, hi, len(sel), len(hit)))
    # wanted class
    want = [i for i, p in enumerate(tp) if params['size_nm'][0] <= p['deq'] <= params['size_nm'][1] and params['aspect'][0] <= p['asp'] <= params['aspect'][1]]
    print('  wanted in tile', len(want), ' detected of wanted', len([i for i in want if i in used]))
    # estimate quality
    rows = []
    for f, p, bd in matches:
        rows.append((p['shape'], p['deq'], f['deq'], f['dproj'], p['asp'], f['asp'], bd))
    shapes = sorted(set(r[0] for r in rows))
    for s in shapes:
        rr = np.array([r[1:] for r in rows if r[0] == s])
        print('   shape %-10s n=%3d  deq_true mean %.1f  deq_est/true median %.2f  dproj/true median %.2f  asp_true med %.2f asp_est med %.2f  pos err med %.1f' % (
            s, len(rr), rr[:, 0].mean(), np.median(rr[:, 1] / rr[:, 0]), np.median(rr[:, 2] / rr[:, 0]), np.median(rr[:, 3]), np.median(rr[:, 4]), np.median(rr[:, 5])))
    # false positives: detections not matched
    unm = [f for f in own if not any(f is mm[0] for mm in matches)]
    print('  unmatched detections', len(unm), ' sizes', np.round(sorted([f['deq'] for f in unm])[:40], 0).tolist())
    # wanted-class F1 estimate in ref tile
    lo_d, hi_d = params['size_nm']
    lo_a, hi_a = params['aspect']
    ret = [f for f in own if lo_d <= f['deq'] <= hi_d and lo_a <= f['asp'] <= hi_a]
    tpn = 0
    usedw = set()
    for f in ret:
        for i in want:
            if i in usedw:
                continue
            if math.hypot(f['x'] - tp[i]['rel'][0], f['y'] - tp[i]['rel'][1]) <= 0.5 * tp[i]['deq'] + 5:
                usedw.add(i)
                tpn += 1
                break
    prec = tpn / max(len(ret), 1)
    rec = tpn / max(len(want), 1)
    print('  WANTED: returned %d tp %d want %d  prec %.2f rec %.2f f1 %.2f' % (len(ret), tpn, len(want), prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)))

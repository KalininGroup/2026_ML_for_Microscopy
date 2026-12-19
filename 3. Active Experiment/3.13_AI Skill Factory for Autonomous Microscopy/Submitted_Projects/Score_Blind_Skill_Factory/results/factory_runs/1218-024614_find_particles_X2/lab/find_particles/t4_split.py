"""Offline: split the misses of try2's candidate pool using truth (development only).
usage: t4_split.py <skill.py>"""
import sys, pickle, math, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
for seed in (273, 189):
    D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); tr = D['truth']
    tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
    x0, y0 = D['x0y0']
    res = mod._analyse(tiles, D['px'], 1024, x0, y0, [0, 1e9], [0, 1e9], True)
    dets = np.array([[d[0], d[1], d[2], d[3], d[9], d[10], d[11], d[12], d[13]] for d in res['detections']])
    print('seed', seed, 'ndet', len(dets), 't', res['edge_doublet_nm'])
    for shape in ('rod', 'cube', 'sphere'):
        for lo, hi in ((10, 30), (20, 60), (40, 120), (0, 1e9)):
            P = [p for p in tr if p['shape'] == shape and lo <= p['d'] <= hi and abs(p['x'] - x0 * 1e9) < 3000 and abs(p['y'] - y0 * 1e9) < 3000]
            if not P:
                continue
            nfound = 0; ratios = []; asp = []; nodet = 0
            for p in P:
                tol = 0.5 * p['d'] + 5
                dd = np.hypot(dets[:, 0] - p['x'], dets[:, 1] - p['y'])
                ok = np.where(dd <= tol)[0]
                if len(ok) == 0:
                    nodet += 1
                    continue
                # nearest detection
                j = ok[np.argmin(dd[ok])]
                ratios.append(dets[j, 2] / p['d']); asp.append(dets[j, 3])
            r = np.array(ratios); a = np.array(asp)
            print('  %-6s d %3d-%3d n %4d no-det %3d (%.2f)  eqd_est/true median %.2f p10 %.2f p90 %.2f  est aspect median %.2f frac(a>=3) %.2f' % (
                shape, lo, hi, len(P), nodet, nodet / len(P), np.median(r) if len(r) else 0, np.percentile(r, 10) if len(r) else 0,
                np.percentile(r, 90) if len(r) else 0, np.median(a) if len(a) else 0, (a >= 3).mean() if len(a) else 0))
    # d-bin breakdown for rods: no-det fraction
    P = [p for p in tr if p['shape'] == 'rod']
    bins = [10, 15, 20, 25, 30, 40, 60, 120]
    for b0, b1 in zip(bins[:-1], bins[1:]):
        Q = [p for p in P if b0 <= p['d'] < b1]
        if not Q:
            continue
        nd = 0; ratio = []
        for p in Q:
            dd = np.hypot(dets[:, 0] - p['x'], dets[:, 1] - p['y'])
            ok = np.where(dd <= 0.5 * p['d'] + 5)[0]
            if len(ok) == 0:
                nd += 1
            else:
                j = ok[np.argmin(dd[ok])]; ratio.append((dets[j, 2] / p['d'], dets[j, 3]))
        ratio = np.array(ratio)
        print('   rod d in [%d,%d): n %d no-det %d (%.2f) med eqd ratio %.2f med asp %.2f' % (b0, b1, len(Q), nd, nd / len(Q), np.median(ratio[:, 0]) if len(ratio) else 0, np.median(ratio[:, 1]) if len(ratio) else 0))
    # true width/length of the rods vs measured W/L of the detection
    Wt = []; Lt = []; Wm = []; Lm = []
    for p in P:
        if p['d'] > 60:
            continue
        dd = np.hypot(dets[:, 0] - p['x'], dets[:, 1] - p['y'])
        ok = np.where(dd <= 0.5 * p['d'] + 5)[0]
        if len(ok) == 0:
            continue
        j = ok[np.argmin(dd[ok])]
        Wt.append(p['size']['d']); Lt.append(p['size']['L']); Lm.append(dets[j, 5]); Wm.append(dets[j, 6])
    Wt, Lt, Wm, Lm = map(np.array, (Wt, Lt, Wm, Lm))
    A = np.vstack([Wt, np.ones_like(Wt)]).T
    print('   rods: mask W vs true w: fit', np.linalg.lstsq(A, Wm, rcond=None)[0], ' mask L vs true L fit', np.linalg.lstsq(np.vstack([Lt, np.ones_like(Lt)]).T, Lm, rcond=None)[0])
    print('   median mask W - true w %.1f nm, mask L - true L %.1f nm; median (W-w)/ (L-l) ' % (np.median(Wm - Wt), np.median(Lm - Lt)))
    C = [p for p in tr if p['shape'] in ('cube', 'sphere')]
    for sh in ('cube', 'sphere'):
        dm = []; dtrue = []
        for p in C:
            if p['shape'] != sh:
                continue
            dd = np.hypot(dets[:, 0] - p['x'], dets[:, 1] - p['y'])
            ok = np.where(dd <= 0.5 * p['d'] + 5)[0]
            if len(ok) == 0:
                continue
            j = ok[np.argmin(dd[ok])]
            dm.append(dets[j, 4]); dtrue.append(p['d'])
        dm = np.array(dm); dtrue = np.array(dtrue)
        if len(dm) > 3:
            print('   %s: dA(mask) - eqd true: median %.1f ; fit dA = %s * d + c' % (sh, np.median(dm - dtrue), np.linalg.lstsq(np.vstack([dtrue, np.ones_like(dtrue)]).T, dm, rcond=None)[0]))

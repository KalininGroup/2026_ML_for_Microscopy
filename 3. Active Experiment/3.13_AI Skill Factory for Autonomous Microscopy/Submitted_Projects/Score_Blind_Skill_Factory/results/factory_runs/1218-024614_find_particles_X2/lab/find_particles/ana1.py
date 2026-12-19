import pickle, numpy as np, sys
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
for seed in (273, 189):
    D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb'))
    P = D['params']; tr = D['truth']
    det = np.array(D['res']['detections'])  # x, y, eqd, a, de, dA, L, W, dark
    want = [t for t in tr if P['size_nm'][0] <= t['d'] <= P['size_nm'][1] and P['aspect'][0] <= t['a'] <= P['aspect'][1]]
    rows = []
    miss = []
    for t in want:
        dd = np.hypot(det[:, 0] - t['x'], det[:, 1] - t['y'])
        j = int(np.argmin(dd))
        if dd[j] <= 0.5 * t['d'] + 5:
            s = t['size']
            rows.append((t['d'], t['a'], s.get('L', 0), s.get('d', 0), det[j, 2], det[j, 3], det[j, 5], det[j, 6], det[j, 7], det[j, 8]))
        else:
            miss.append((t['d'], t['a'], t['size'].get('L', 0), t['size'].get('d', 0), dd[j]))
    R = np.array(rows)
    print('seed', seed, 'matched-by-pos', len(R), 'missed', len(miss))
    # columns: d, a, Ltrue, wtrue, eqd, a_meas, dA, Lm, Wm, dark
    print(' L_meas vs L_true: slope/intercept', np.polyfit(R[:, 2], R[:, 7], 1))
    print(' W_meas vs w_true: slope/intercept', np.polyfit(R[:, 3], R[:, 8], 1))
    print(' eqd_meas vs d_true', np.polyfit(R[:, 0], R[:, 4], 1), 'ratio med', np.median(R[:, 4] / R[:, 0]))
    ok = (R[:, 4] >= P['size_nm'][0]) & (R[:, 4] <= P['size_nm'][1]) & (R[:, 5] >= P['aspect'][0]) & (R[:, 5] <= P['aspect'][1])
    print(' pass window', ok.sum(), 'of', len(R))
    print(' fail: size too small', ((R[:, 4] < P['size_nm'][0])).sum(), 'too big', (R[:, 4] > P['size_nm'][1]).sum(), 'aspect <', (R[:, 5] < P['aspect'][0]).sum())
    print(' fail rows (d,a,L,w, eqd_m, a_m, Lm, Wm):')
    for r in R[~ok][:14]:
        print('   d%.1f a%.1f L%.0f w%.1f | eqd %.1f a %.2f Lm %.0f Wm %.1f dark %.1f' % (r[0], r[1], r[2], r[3], r[4], r[5], r[7], r[8], r[9]))
    M = np.array(miss)
    print(' missed: d median %.1f, a median %.2f, L med %.0f, w med %.1f ; true w<8nm: %d of %d' % (np.median(M[:, 0]), np.median(M[:, 1]), np.median(M[:, 2]), np.median(M[:, 3]), (M[:, 3] < 8).sum(), len(M)))
    print(' matched: d median %.1f, a median %.2f, L med %.0f, w med %.1f' % (np.median(R[:, 0]), np.median(R[:, 1]), np.median(R[:, 2]), np.median(R[:, 3])))
    # all detections: how many are near any truth (any particle)
    allx = np.array([[t['x'], t['y'], t['d']] for t in tr])
    nfp = 0
    wantpos = np.array([[t['x'], t['y'], t['d']] for t in want])
    # window-passing detections
    pas = det[(det[:, 2] >= P['size_nm'][0]) & (det[:, 2] <= P['size_nm'][1]) & (det[:, 3] >= P['aspect'][0]) & (det[:, 3] <= P['aspect'][1])]
    fp_other = 0; fp_none = 0
    for d in pas:
        dw = np.hypot(wantpos[:, 0] - d[0], wantpos[:, 1] - d[1]) - (0.5 * wantpos[:, 2] + 5)
        if (dw <= 0).any():
            continue
        da = np.hypot(allx[:, 0] - d[0], allx[:, 1] - d[1]) - (0.5 * allx[:, 2] + 5)
        if (da <= 0).any():
            fp_other += 1
        else:
            fp_none += 1
    print(' window-passing detections', len(pas), ' not-wanted-but-real-particle', fp_other, ' no particle at all', fp_none)

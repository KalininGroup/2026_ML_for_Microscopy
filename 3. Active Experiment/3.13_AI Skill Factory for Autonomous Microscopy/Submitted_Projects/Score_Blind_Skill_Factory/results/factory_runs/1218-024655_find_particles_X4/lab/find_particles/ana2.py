import pickle, numpy as np
B = 'results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/'
for seed in (262, 16):
    d = pickle.load(open(B + 'exp1_seed%d.pkl' % seed, 'rb'))
    allp = d['allp']
    P = np.array([[p['x_nm'], p['y_nm']] for p in allp])
    Dall = np.array([p['equivalent_diameter_nm'] for p in allp])
    det = d['det']
    print('seed', seed)
    nd, dt = [], []
    for r in d['rows']:
        dd = np.hypot(P[:, 0] - r['x'], P[:, 1] - r['y'])
        dd[dd < 1e-6] = 1e9
        j = int(np.argmin(dd))
        gap = dd[j] - 0.5 * r['D'] - 0.5 * Dall[j]       # centre distance minus radii (rough, rods are longer)
        # number of true particles within 100 nm centre distance
        n100 = int((dd < 100).sum())
        (nd if r['ndet'] == 0 else dt).append((gap, n100, dd[j]))
    for name, lst in (('undetected', nd), ('detected', dt)):
        a = np.array(lst)
        print('  %-10s n %3d  centre-dist nearest q10/50/90 %s  gap<10nm frac %.2f  n within 100nm mean %.2f' % (
            name, len(a), np.percentile(a[:, 2], [10, 50, 90]).round(0), (a[:, 0] < 10).mean(), a[:, 1].mean()))
    # detection objects: how many detections lie near each undetected particle (within 2 tol)? i.e. merged blob
    mb = 0
    for r in d['rows']:
        if r['ndet'] == 0:
            dd = np.hypot(det[:, 0] - r['x'], det[:, 1] - r['y'])
            j = int(np.argmin(dd))
            if dd[j] < 150:
                mb += 1
    print('  undetected with some detection within 150 nm:', mb, 'of', len(nd))
    # eqd of the nearest detection for undetected
    ests = []
    for r in d['rows']:
        if r['ndet'] == 0:
            dd = np.hypot(det[:, 0] - r['x'], det[:, 1] - r['y']); j = int(np.argmin(dd))
            ests.append((dd[j], det[j, 2], det[j, 3], det[j, 5], det[j, 6], det[j, 7], r['D']))
    e = np.array(ests)
    print('  undetected: nearest det dist q10/50/90', np.percentile(e[:, 0], [10, 50, 90]).round(0),
          ' its dA q50', np.percentile(e[:, 3], 50).round(0), ' L q50', np.percentile(e[:, 4], 50).round(0))
    # density of all detections vs true particles
    print('  n true all', len(allp), ' n det', len(det))

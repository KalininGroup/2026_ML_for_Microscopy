"""1.14: a median can hide bad pixels. For the cubic spline: in how many pixels is the error larger than the typical change between the two scans, and does
thinning make the two scans disagree more? Same two test maps and the same unseen side as run_recon.py (40 lines each).
Last part: does thinning move the contact point of 1.15 (first touch, dynamic fit)? Soft and stiff pixels apart.
Needs calib.json of ../c1_13_force_segmentation/calibrate.py. Usage: python tails.py   (a few minutes, prints only)"""
from run_recon import *
rng = np.random.default_rng(0); FI = files(); warn = np.seterr(all='ignore')
for f in TEST:
    lines = np.sort(rng.choice(512, 40, replace=False)); X = []; cal = calib.load(OUT, f)
    for seg in (0, 1): m = Map(FI[f], seg); c0 = PLACE[int(round(m.size_um))][1]; X.append(feat.to_x(np.concatenate([m.rows(r, r + 1)[0][c0:] for r in lines]), m)[1])
    Q = [quantities(x, m, cal) for x in X]
    for k in ('adhesion_nN', 'slope'):
        change = np.nanmedian(np.abs(Q[0][k] - Q[1][k])); print('map %d, %s: %d curves, median change between the two scans %.4f' % (f, k, len(X[0]), change))
        for s in (8, 16):
            for acq in ('drop', 'filter'):
                q = [quantities(interp(record(x, s, acq), known(s), 'cubic'), m, cal)[k] for x in X]; e = np.abs(q[0] - Q[0][k])
                print('   1 in %2d %-6s error: median %.4f, 95th percentile %.4f, above that change in %.1f %% of the pixels; change between two thinned scans %.4f' % (s, acq, np.nanmedian(e), np.nanpercentile(e, 95), 100 * np.nanmean(e > change), np.nanmedian(np.abs(q[0] - q[1]))))
    pick = np.random.default_rng(1).choice(len(X[0]), 1500, replace=False); z0 = calib.position(m.fw * m.nm_per_count, cal)[None]; x = [v[pick] for v in X]; t = [methods.dynamic_fit(v, z0 + v) for v in x]; soft = Q[0]['slope'][pick] < 0.7; zs = methods._smooth(z0 + x[0], 5); at = lambda v: zs[np.arange(len(zs)), np.round(v).astype(int)]
    for n, g in (('soft', soft), ('stiff', ~soft)):
        print('map %d, first touch, %s: %d curves, median change between the two scans %.1f samples' % (f, n, g.sum(), np.median(np.abs(t[0] - t[1])[g])))
    for s in (4, 8, 16):
        for acq in ('drop', 'filter'):
            y = interp(record(x[0], s, acq), known(s), 'cubic'); d = methods.dynamic_fit(y, z0 + y) - t[0]; h = np.abs(at(t[0] + d) - at(t[0]))
            print('   1 in %2d %-6s first touch moves by, median |change| (90th percentile): ' % (s, acq) + '; '.join('%s %.1f (%.1f) samples, %.1f nm' % (n, np.median(np.abs(d[g])), np.percentile(np.abs(d[g]), 90), np.median(h[g])) for n, g in (('soft', soft), ('stiff', ~soft))))

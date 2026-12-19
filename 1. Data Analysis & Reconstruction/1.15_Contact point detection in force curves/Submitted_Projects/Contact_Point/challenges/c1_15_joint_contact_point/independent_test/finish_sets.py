"""Adds to a set: shift (the roll that brings the lowest free position to sample 306), and looks_real (push, dip, ringing and noise within the 1-99 % range of the real pixels of that lever and material, widened by a factor 1.5)."""
import sys, numpy as np, make_sets as ms
LV = ms.levers()
for p in sys.argv[1:]:
    S = dict(np.load(p)); n = len(S['x']); S['looks_real'] = np.zeros(n, bool); S['shift'] = np.array([306 - int(L['P'].argmin()) for L in LV])[S['lever']]
    for i, L in enumerate(LV):
        for s in (True, False):
            j = np.flatnonzero((S['lever'] == i) & (S['soft'] == s)); f, _ = ms.features(S['x'][j].astype(float), L['fw'], L['period'], L['Qf'], L['first']); ok = np.ones(len(j), bool)
            for k in ('peak', 'dip', 'ring', 'noise'): lo, hi = np.percentile(L['f'][k][L['soft'] == s], [1, 99]); lo, hi = (lo * 1.5, hi / 1.5) if k == 'dip' else (lo / 1.5, hi * 1.5); ok &= (f[k] >= lo) & (f[k] <= hi)
            S['looks_real'][j] = ok
    np.savez_compressed(p, **S); print(p, n, 'curves, looks real %.0f %%' % (100 * S['looks_real'].mean()))

"""How well does a contact point repeat on real curves, at the SAME share of curves refused? The surface has not moved between the two scans of a map, so topography + height of the tip at contact must be the
same in both. Printed: the median size of its change, divided by the square root of 2 = scatter of one scan (nm). Line by line the median is removed, soft and stiff apart. Every method keeps its own surest
curves, the same share of soft and of stiff, so neither the mix of materials nor the number of refusals can decide. Interval: bootstrap over the 48 image lines.
The scatter contains the error of the topography itself and is blind to a constant error; a contact at one fixed time scatters little too (last line). It is NOT the distance from the truth.
Usage: python repeatability.py real.npz real_final.npz leftover.npz OUT.txt   (real_final.npz: written by real_test.py)"""
import sys, warnings, numpy as np
warnings.simplefilter('ignore'); R, F = (np.load(p, allow_pickle=True) for p in sys.argv[1:3]); use = ~np.isin(np.arange(2304), np.load(sys.argv[3])['pick']); NAMES = ('slow lever', '10 kHz', '18 kHz'); out = []
METHODS = {k: k for k in ('joint A, touch', 'joint B, touch', 'colleague')}


def height(i, scan, t):
    x, P = R['%d_x%d' % (i, scan)], R['%d_P' % i]; u = np.clip(t, 0, 610.9); j = u.astype(int); a = np.arange(len(u)); z = P[None] + x - np.median(x[:, 40:130], 1)[:, None]; return z[a, j] * (1 - u + j) + z[a, j + 1] * (u - j)

def change(i, t0, t1, soft):
    """nm: change of topography + contact height between the scans, line medians removed within soft and within stiff"""
    d = height(i, 1, t1) - height(i, 0, t0) + R['%d_topo1' % i].astype(float) - R['%d_topo0' % i]; r = np.full(2304, np.nan)
    for c in (soft & use, ~soft & use): w = np.where(c, d, np.nan).reshape(48, 48); r = np.where(c, (w - np.nanmedian(w, 1, keepdims=True)).ravel(), r)
    return r

def scatter(r, m): return float(np.nanmedian(np.abs(r[m])) / 2 ** .5)

def kept(v, soft, share):
    """the surest share of soft and of stiff by the method's own uncertainty"""
    m = np.zeros(2304, bool); u = v[4] + 1e-6 * np.random.default_rng(0).random(2304)
    for c in (soft & use, ~soft & use): j = np.flatnonzero(c); m[j[np.argsort(u[j])[:int(share * len(j))]]] = True
    return m


line = np.arange(2304) // 48; rng = np.random.default_rng(0)
def say(s): out.append(s); print(s, flush=True)
for i, name in enumerate(NAMES):
    soft = R['%d_slope' % i] < (.65, .86, .75)[i]; V = {n: F['%d|%s' % (i, k)] for k, n in METHODS.items()}; D = {k: change(i, v[0], v[1], soft) for k, v in V.items()}; say('\n%s: scatter of one scan, nm: all / soft / stiff' % name)
    for share in (1., .8, .6, .4):
        M = {k: kept(v, soft, share) for k, v in V.items()}; say('  %3.0f %% kept   ' % (100 * share) + ' | '.join('%s %.2f / %.2f / %.2f' % (k, scatter(D[k], M[k]), scatter(D[k], M[k] & soft), scatter(D[k], M[k] & ~soft)) for k in V))
        pick = [np.concatenate([np.flatnonzero(line == l) for l in g]) for g in rng.integers(0, 48, (300, 48))]; a, b = 'joint A, touch', 'colleague'
        for lab, c in (('all', soft | ~soft), ('soft', soft), ('stiff', ~soft)): d = [scatter(D[a][g], (M[a] & c)[g]) - scatter(D[b][g], (M[b] & c)[g]) for g in pick]; say('      joint minus colleague, %-5s 95 %% of the resamplings: %+.2f to %+.2f' % (lab, *np.percentile(d, [2.5, 97.5])))
    no = {k: (v[2] + v[3]) > 0 for k, v in V.items()}
    for lab, c in (('soft', soft & use), ('stiff', ~soft & use)):
        for g, m in (('both keep', c & ~no['joint A, touch'] & ~no['colleague']), ('only the colleague keeps', c & no['joint A, touch'] & ~no['colleague']), ('only the joint keeps', c & ~no['joint A, touch'] & no['colleague']), ('both refuse', c & no['joint A, touch'] & no['colleague'])):
            if m.sum() >= 15: say('  %-5s %-25s %4d curves: joint %.2f, colleague %.2f' % (lab, g, m.sum(), scatter(D['joint A, touch'], m), scatter(D['colleague'], m)))
    t = [np.where(soft, np.median(V['joint A, touch'][0][soft]), np.median(V['joint A, touch'][0][~soft]))] * 2; c = change(i, *t, soft); say('  for comparison, one fixed time for all soft and one for all stiff curves: soft %.2f, stiff %.2f; topography alone: soft %.2f, stiff %.2f' % (scatter(c, soft & use), scatter(c, ~soft & use), *(lambda q: (scatter(q, soft & use), scatter(q, ~soft & use)))(change(i, np.zeros(2304), np.zeros(2304), soft) * 0 + np.where(soft, *[(lambda w: (w - np.nanmedian(w, 1, keepdims=True)).ravel())(np.where(q, R['%d_topo1' % i].astype(float) - R['%d_topo0' % i], np.nan).reshape(48, 48)) for q in (soft & use, ~soft & use)]))))
open(sys.argv[4], 'w').write('\n'.join(out).strip() + '\n')

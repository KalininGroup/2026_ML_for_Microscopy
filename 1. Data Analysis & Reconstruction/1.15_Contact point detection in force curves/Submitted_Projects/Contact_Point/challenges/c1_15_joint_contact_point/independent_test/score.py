"""Scores as written down before the test. A result file of a method (RESULTS/<set>_<method>.npz) holds, in the order of the set: ft, ft_u, ft_no (refused by its own rule), sm, sm_u, sm_no; nan = no answer. A method without uncertainty or without
the minimum leaves the arrays out. python score.py SET.npz METHOD.npz [...]  |  python score.py --selftest SET.npz"""
import sys, os, json, numpy as np
LEVER = ('slow', 'WM08 10kHz', 'WM08 18kHz'); BAD = 1e3; B = 2000


def errors(S, t, label):
    """(nm, samples): true tip height at the stated moment against the height at the true moment; no answer = BAD"""
    T = S['true']; a = np.arange(len(T)); f = lambda v: (lambda u, i: T[a, i] * (1 - u + i) + T[a, i + 1] * (u - i))(*(lambda u: (u, u.astype(int)))(np.clip(v, 0, 610.999))); ok = np.isfinite(t); q = np.where(ok, t, 0.)
    return np.where(ok, f(q) - f(S[label]), BAD), np.where(ok, q - S[label], BAD)


def modulus(S, t):
    """relative error of the modulus that the error of the touch alone causes: (true depth / found depth)^1.5 - 1 at the largest push; inf if the found depth is not positive"""
    h = errors(S, t, 'ft')[0]; d = S['depth']; g = d + h; return np.where((g > 0) & (h != BAD), (np.maximum(d, 0) / np.maximum(g, 1e-9)) ** 1.5 - 1, np.inf)


def boot(a, b, strata, r, stat):
    """paired bootstrap inside the strata: interval of stat(a) - stat(b)"""
    idx = [np.flatnonzero(strata == s) for s in np.unique(strata)]; D = []
    for _ in range(B): j = np.concatenate([i[r.integers(len(i), size=len(i))] for i in idx]); D.append(stat(a[j]) - stat(b[j]))
    return [float(stat(a) - stat(b)), *np.percentile(D, [2.5, 97.5]).tolist()]

q50, q90 = (lambda v: np.median(v)), (lambda v: np.percentile(v, 90))
def best(u, share=.8): return np.argsort(np.argsort(np.where(np.isfinite(u), u, np.inf), kind='stable')) < share * len(u)
def line(h): return '%6.2f /%7.2f' % (q50(h), q90(h)) if len(h) > 9 else '      -        '


def verdict(d50, d90, m50, m90):
    """better: the whole interval below zero and at least 10 % of the rival's value; worse: the mirror"""
    f = lambda d, rival: 'better' if d[2] < 0 and -d[0] >= .1 * rival else 'worse' if d[1] > 0 and d[0] >= .1 * (rival + d[0]) else 'same'
    a, b = f(d50, m50), f(d90, m90); return ('WIN' if 'better' in (a, b) and 'worse' not in (a, b) else 'LOSS' if 'worse' in (a, b) and 'better' not in (a, b) else 'TIE'), a, b


def report(S, M, ours):
    r = np.random.default_rng(0); strata = np.array(['%s|%d|%s|%s' % q for q in zip(S['kind'], S['lever'], S['soft'], S['law'])]); out = {}; isA = S['kind'][0] == 'A'
    has = (S['sm'] - S['ft'] >= 1) & (np.array([np.interp(f, np.arange(612), c) - c[int(round(m))] for f, m, c in zip(S['ft'], S['sm'], S['clean'])]) > 2 * S['sdn'])
    cells = {'all': np.ones(len(strata), bool)} | {'%s %s' % (LEVER[i], 'soft' if s else 'stiff'): (S['lever'] == i) & (S['soft'] == s) for i in range(3) for s in (True, False)} | ({'law ' + k: S['law'] == k for k in np.unique(S['law'])} if isA else {'outside: ' + k: S['kind'] == k for k in np.unique(S['kind'])}) | {'looks real': S['looks_real']}
    for lab, use in (('ft', np.ones(len(strata), bool)), ('sm', has)):
        print('\n=== %s, %d curves. nm, median / 90 %%: all | surest 80 %% | kept by its own rule, refused' % ({'ft': 'FIRST TOUCH', 'sm': 'SNAP-IN MINIMUM (curves with a visible dip)'}[lab], use.sum())); E = {}
        for m, R in M.items():
            if lab not in R: continue
            h, s = (np.abs(v) for v in errors(S, R[lab], lab)); E[m] = h; u = R.get(lab + '_u'); no = R.get(lab + '_no'); o = out.setdefault(lab, {})[m] = {}
            for c, j in cells.items():
                j = j & use
                if j.sum() < 10: continue          # too few curves for a 90 % distance
                k = j & ~no if no is not None else None; b = np.zeros(len(j), bool)
                if u is not None: b[np.flatnonzero(j)[best(u[j])]] = True
                o[c] = dict(n=int(j.sum()), all=[q50(h[j]), q90(h[j])], samples=[q50(s[j]), q90(s[j])], best80=[q50(h[b]), q90(h[b])] if b.sum() > 9 else None, kept=[q50(h[k]), q90(h[k])] if no is not None and k.sum() > 9 else None, refused=float(no[j].mean()) if no is not None else None, bad_kept=float((s[k] > 5).mean()) if no is not None and k.sum() else None, bad_refused=float((s[j & no] > 5).mean()) if no is not None and (j & no).sum() else None)
                if lab == 'ft' and 'soft' in c or c == 'all' and lab == 'ft': e = np.abs(modulus(S, R['ft']))[j & S['soft'] & (S['depth'] > 3)]; o[c]['modulus'] = [float(np.median(e)), float((e > .5).mean())] if len(e) else None
                if c == 'all': print('%-34s %s | %s | %s %s  modulus error, soft: median %s, above 50 %%: %s' % (m, line(h[j]), line(h[b]), line(h[k]) if k is not None else '      -        ', '%3.0f %%' % (100 * no[j].mean()) if no is not None else '   - ', *(('%.0f %%' % (100 * v) for v in o[c]['modulus']) if o[c].get('modulus') else ('-', '-'))))
            g = [k for k in o if k.startswith(('law', 'outside'))]; w = max(g, key=lambda k: o[k]['all'][0]); o['worst group'] = [w, *o[w]['all']]
        for c in [c for c in list(cells)[1:] if c in next(iter(out[lab].values()))]: print('  %-22s' % c + '  '.join('%s %.2f/%.1f' % (m[:16], *out[lab][m][c]['all']) for m in E))
        print('  worst group            ' + '  '.join('%s: %s %.2f' % (m[:16], *out[lab][m]['worst group'][:2]) for m in E))
        if ours in E:
            for m in E:
                if m == ours: continue
                a, b = E[ours][use], E[m][use]; d5, d9 = boot(a, b, strata[use], r, q50), boot(a, b, strata[use], r, q90); v = verdict(d5, d9, q50(b), q90(b)); o = out[lab][m]['against'] = dict(median=d5, p90=d9, verdict=v); print('  %s - %s: median %+.2f (%.2f to %.2f), 90 %% %+.2f (%.2f to %.2f): %s %s' % (ours, m, *d5, *d9, v[0], v[1:]))
                if lab + '_u' in M[m] and lab + '_u' in M[ours]:
                    ja, jb = best(M[ours][lab + '_u'][use]), best(M[m][lab + '_u'][use]); D = []; n = len(a); idx = [np.flatnonzero(strata[use] == s) for s in np.unique(strata[use])]
                    for _ in range(B): j = np.concatenate([i[r.integers(len(i), size=len(i))] for i in idx]); x, y = a[j][ja[j]], b[j][jb[j]]; D.append((q50(x) - q50(y), q90(x) - q90(y)))
                    D = np.array(D); e5, e9 = ([float(f(a[ja]) - f(b[jb])), *np.percentile(D[:, k], [2.5, 97.5]).tolist()] for k, f in enumerate((q50, q90))); v = verdict(e5, e9, q50(b[jb]), q90(b[jb])); o['equal coverage'] = dict(median=e5, p90=e9, verdict=v); print('      surest 80 %%: median %+.2f (%.2f to %.2f), 90 %% %+.2f (%.2f to %.2f): %s' % (*e5, *e9, v[0]))
    return out


def load(path): q = np.load(path); return {k: q[k] for k in q.files}

if __name__ == '__main__':
    if sys.argv[1] == '--selftest':          # invented methods with known errors: the score must give back what was put in
        S = load(sys.argv[2]); r = np.random.default_rng(1); n = len(S['ft']); g = r.normal(size=n); w = np.exp(r.normal(size=n)); M = {}
        for nm, f in (('truth', 0.), ('good', 1.), ('good again', 1.), ('poor', 3.)): e = f * w * (g if nm != 'good again' else r.normal(size=n)); M[nm] = dict(ft=S['ft'] + e, ft_u=w * f, ft_no=w > 3, sm=S['sm'] + e, sm_u=w * f, sm_no=w > 3)
        M['no answers'] = dict(ft=np.full(n, np.nan), ft_no=np.ones(n, bool)); M['minimum as touch'] = dict(ft=S['sm']); report(S, M, 'good'); sys.exit()
    S = load(sys.argv[1]); M = {os.path.basename(p)[:-4].split('_', 1)[1]: load(p) for p in sys.argv[2:]}; json.dump(report(S, M, 'joint A'), open('scores_%s.json' % os.path.basename(sys.argv[1])[:-4], 'w'), indent=1)

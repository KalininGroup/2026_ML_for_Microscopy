"""All methods on real maps, the same 48 x 48 pixels in both scans. There is no truth here: agreement between two scans shows that an answer repeats, not that it is right.
To tell a real reading from a constant answer, the same difference is given for pairs of DIFFERENT pixels.
Height test: the feedback does not hold the lever at the same height in both scans. Where it sits lower, the contact must come earlier by the same amount, because the surface has not moved:
height of the surface = topography + tip height at contact. So between the scans the change of topography against the change of contact height must have slope -1, and their sum must vary less than the
topography alone. Errors of the contact point pull the slope towards 0. The topography plays no part in finding the contact. Usage: python real_test.py real.npz COLLEAGUE.pt OUT.json --joint W.pt [...]"""
import argparse, json, multiprocessing as mp, numpy as np, torch, contestants as c, network
from scipy.stats import spearmanr


def curves(R, i, seg):
    g = lambda k: R['%d_%s' % (i, k)]; x = g('x%d' % seg); n = len(x); P = np.broadcast_to(g('P')[None], (n, 612)); p = int(g('nraw'))
    return dict(name='real', x=x, P=P, fw=g('fw').astype(float), k=float(g('k')), period=np.full(n, float(g('period'))), raw=np.full(n, p), shift=306 - int(P[0].argmin()), true=P + x, counts=g('raw%d' % seg), nm=float(g('nm')), soft=g('slope') < {612: .65, 300: .86, 166: .75}[p])


def height_test(R, i, t, t2, ok, grid=48):
    """slope and correlation of the topography change on the change of contact height, and spread (nm, robust) of the topography change alone and of the sum; line by line medians removed"""
    h = []
    for q, v in ((0, t), (1, t2)): x, P = R['%d_x%d' % (i, q)], R['%d_P' % i]; z = P[None] + x - np.median(x[:, 40:130], 1, keepdims=True); u = np.clip(v, 0, 610.9); j = u.astype(int); a = np.arange(len(u)); h.append(z[a, j] * (1 - u + j) + z[a, j + 1] * (u - j))
    flat = lambda v: (lambda w: (w - np.nanmedian(w, 1, keepdims=True)).ravel())(np.where(ok, v, np.nan).reshape(grid, grid)); dh = flat(h[1] - h[0]); dz = flat(R['%d_topo1' % i].astype(float) - R['%d_topo0' % i]); mad = lambda v: 1.4826 * float(np.nanmedian(np.abs(v - np.nanmedian(v)))); g = np.isfinite(dh) & np.isfinite(dz)
    if g.sum() < 50: return [np.nan] * 4
    g &= (np.abs(dh) < 5 * mad(dh) + .1) & (np.abs(dz) < 5 * mad(dz)); return [float(np.polyfit(dh[g], dz[g], 1)[0]), float(np.corrcoef(dh[g], dz[g])[0, 1]), mad(dz), mad(dz + dh)]


def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('real'); A('colleague'); A('out'); A('--joint', nargs='*', default=[]); A('--older', default=''); A('--settings', default=''); A('--cpu', type=int, default=14); A('--limits', default=''); A('--without', default='', help='leftover.npz: the pixels used for it are left out here'); a = ap.parse_args()
    pool = mp.get_context('fork').Pool(a.cpu); dv = 'cuda' if torch.cuda.is_available() else 'cpu'; R = dict(np.load(a.real, allow_pickle=True)); J = c.colleague.load_ensemble(a.colleague); JOLD = c.colleague_old.load_ensemble(a.older) if a.older else None; Q = {p.split('/')[-1]: network.load(p, dv) for p in a.joint}; torch.set_num_threads(a.cpu); out = {}; keep = {}
    lim = {p: json.load(open(a.limits))[p]['limit'] if a.limits else 2.5 for p in Q}
    for i in range(3):
        name = str(R['%d_name' % i]); S = [curves(R, i, s) for s in (0, 1)]; soft = S[0]['soft']; E = {}; ring = c.methods.ringing(S[0]['x'], S[0]['P'], float(S[0]['period'][0])); print('\n%s: ringing %.1f samples, Q %.0f; soft share %.2f' % (name, *ring[:2], soft.mean()))
        E['dip minimum'] = [(c.run_marker(s, 'dip_min', dict(nsig=4.)), None, None) for s in S]; E['fastest fall'] = [(c.run_marker(s, 'fastest', dict(nsig=4.)), None, None) for s in S]; E['our fit'] = [(t, u, u > 5) for t, u in (c.run_fit(s, pool) for s in S)]; jn, jg = [[c.run_colleague(J, s, w) for s in S] for w in (True, 'given')]; E |= {'colleague': [(t[0], u[0], f) for t, u, f in jn], 'colleague, minimum': [(t[1], u[1], f) for t, u, f in jn], 'colleague, given turn': [(t[0], u[0], f) for t, u, f in jg]}
        if a.older: E['colleague, older'] = [(t[0], u[0], f) for t, u, f in (c.run_colleague(JOLD, s, True, True) for s in S)]
        if a.settings:          # the methods without training, with the settings chosen per lever on development curves
            M = json.load(open(a.settings))[('slow', 'WM08 10kHz', 'WM08 18kHz')[i]]; xs = [s['x'].astype(np.float32) for s in S]; E['marker: ' + M['ft']['marker']['name']] = [(c.run_marker(s, M['ft']['marker']['name'], M['ft']['marker']['settings']), None, None) for s in S]
            E['ratio of variances'] = [(c.rivals.rov(x, **M['ft']['rov']['settings']), None, None) for x in xs]; E['lever model'] = [(t, None, ~has) for t, has in (c.rivals.lever(x, s['P'], ring[:2], **M['lever_model']['settings']) for x, s in zip(xs, S))]
        for p, nets in Q.items():
            both = [c.run_joint(nets, s) for s in S]
            for l, lab in enumerate(('touch', 'minimum')): E['joint %s, %s' % (p[:-3], lab)] = [(t[:, l], u[:, l], u[:, l] > lim[p]) for t, u, _ in both]
        dip = E['dip minimum'][0][0]; o = out[name] = {}; use = ~np.isin(np.arange(len(dip)), np.load(a.without)['pick']) if a.without else np.ones(len(dip), bool); rng = np.random.default_rng(0); idx = np.where(use)[0]; perm = np.arange(len(dip)); perm[idx] = rng.permutation(idx); sf, st = soft & use, ~soft & use; med = lambda v: float(np.median(v)) if len(v) else np.nan
        print('  %-34s refused (soft, stiff) | two scans differ: samples, nm, rank; other pixel: samples | kept curves: samples, rank | after the dip minimum, samples (soft, stiff), nm | median position' % '')
        for k, ((t, u, f), (t2, u2, f2)) in E.items():
            f = np.zeros(len(t), bool) if f is None else f; f2 = np.zeros(len(t), bool) if f2 is None else f2; ok = ~f & ~f2 & use; D = dict(true=S[0]['true'], a=t2, dip=dip); nm = np.abs(c.miss(D, t, 'a')[1]); d = c.miss(D, t, 'dip')
            r = o[k] = dict(refused=float(f[use].mean()), refused_soft=float(f[sf].mean()), refused_stiff=float(f[st].mean()), scans=med(np.abs(t - t2)[use]), scans_nm=med(nm[use]), rank=float(spearmanr(t[use], t2[use])[0]), other_pixel=med(np.abs(t - t2[perm])[use]), kept_scans=med(np.abs(t - t2)[ok]), kept_rank=float(spearmanr(t[ok], t2[ok])[0]) if ok.sum() > 20 else np.nan, after_dip=[med(d[0][sf]), med(d[0][st])], after_dip_nm=[med(d[1][sf]), med(d[1][st])], position=[med(t[sf]), med(t[st])], spread=None if u is None else med(u[use]))
            for q, m in (('height', use), ('height_kept', ok), ('height_soft', sf), ('height_stiff', st), ('height_soft_kept', sf & ok)): r[q] = height_test(R, i, t, t2, m)
            print('  %-34s %3.0f %% (%3.0f, %3.0f) | %5.1f %5.1f %5.2f; %5.1f | %5.1f %5.2f | %+6.1f %+6.1f, %+5.1f %+5.1f | %.0f %.0f%s' % (k, 100 * r['refused'], 100 * r['refused_soft'], 100 * r['refused_stiff'], r['scans'], r['scans_nm'], r['rank'], r['other_pixel'], r['kept_scans'], r['kept_rank'], *r['after_dip'], *r['after_dip_nm'], *r['position'], '' if u is None else ' | spread %.1f' % r['spread']), flush=True)
            print('        height test: slope, r, topography alone, sum (nm): all %s | kept %s | soft %s | stiff %s | soft, kept %s' % tuple('%+.2f %+.2f %.1f %.1f' % tuple(r[q]) for q in ('height', 'height_kept', 'height_soft', 'height_stiff', 'height_soft_kept')), flush=True)
            keep['%d|%s' % (i, k)] = np.stack([t, t2, f, f2, np.zeros(len(t)) if u is None else u])
        json.dump(out, open(a.out, 'w'), indent=1); np.savez_compressed(a.out.replace('.json', '.npz'), **keep)


if __name__ == '__main__': main()

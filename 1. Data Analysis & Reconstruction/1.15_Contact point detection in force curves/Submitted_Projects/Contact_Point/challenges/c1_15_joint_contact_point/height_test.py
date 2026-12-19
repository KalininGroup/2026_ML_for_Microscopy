"""The test on real curves that needs no simulator, on many pixels: the topography at zero force (the height of the undeformed surface) must be the same in both scans. Between the two scans of a map the feedback holds the lever at slightly different heights. The surface has not moved, so
    topography + height of the tip at contact
must be the same in both scans: the change of one against the change of the other has slope -1 if the contact point has no error. Errors pull slope and correlation towards 0; an answer that is always the same
gives no correlation. The topography is not used by any method. Interval: bootstrap over image lines. Every method sees the same pixels; those used for leftover.npz are left out.
It rewards any sharp feature that repeats, right or wrong, and cannot see a constant error: the moment when the force has risen and even one fixed time for all curves are printed beside the methods as a check.
Usage: python height_test.py COLLEAGUE.pt JOINT.pt OUT.json FILE.nhf [...] [--older W.pt] [--settings weights/settings.json] [--simple: only the marks that need no network; write - for both weights]   (the fit is not run here: too slow for whole maps; real_test.py has it on 48 x 48 pixels)"""
import argparse, json, numpy as np, torch, contestants as c, network, leftover
from real_curves import AnyMap, calib, feat, pixel_shift

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('colleague'); A('joint', help='several with commas'); A('out'); A('files', nargs='+'); A('--older', default=''); A('--settings', default=''); A('--lines', type=int, default=256); A('--simple', action='store_true'); a = ap.parse_args(); dv = 'cuda' if torch.cuda.is_available() else 'cpu'; out, keep = {}, {}
    J = None if a.simple else c.colleague.load_ensemble(a.colleague); JO = c.colleague_old.load_ensemble(a.older) if a.older else None; Q = {p.split('/')[-1][:-3]: network.load(p, dv) for p in ([] if a.simple else a.joint.split(','))}; used = np.load('leftover.npz')['pick']
    for f in a.files:
        M = [AnyMap(f, q) for q in (0, 1)]; m = M[0]; slow = m.nraw == 612; cal = dict(a=1.1, phi=-3.) if slow else dict(a=m.stored_a, phi=m.stored_phi); dx = pixel_shift(M[0].topo, M[1].topo); rows = np.unique(np.linspace(0, m.npix - 1, a.lines).astype(int)); n = m.nx - abs(dx); cols = [np.arange(n) + max(-dx, 0), np.arange(n) + max(dx, 0)]
        fw = m.fw * m.nm_per_count; P = calib.position(fw, cal); per = 612 * m.freq / float(m.attrs['spm_probe_calibration_resonance_frequency']); H, T, X0 = [], [], None
        for q in (0, 1):
            x = feat.to_x(np.concatenate([M[q].rows(r, r + 1)[0][cols[q]] for r in rows]), m)[1].astype(np.float32); T.append(M[q].topo[rows][:, cols[q]].astype(float)); k = len(x); far = np.median(x[:, 40:130], 1); X0 = x if q == 0 else X0
            S = dict(name='real', x=x, P=np.broadcast_to(P[None], (k, 612)), fw=fw, k=m.k, period=np.full(k, per), raw=np.full(k, m.nraw), shift=306 - int(P.argmin())); E = {}
            if J: t, u, r = c.run_colleague(J, S); E['colleague'], E['colleague, minimum'] = (t[0], r), (t[1], r)
            if JO: t, u, r = c.run_colleague(JO, S, True, True); E['colleague, older'] = (t[0], r)
            for p, nets in Q.items():
                o = [c.run_joint(nets, {kk: (v[b:b + 20000] if isinstance(v, np.ndarray) and len(v) == k else v) for kk, v in S.items()}) for b in range(0, k, 20000)]; t = np.concatenate([v[0] for v in o]); E['joint %s' % p], E['joint %s, minimum' % p] = (t[:, 0], None), (t[:, 1], None)
                if p == 'A' and q == 0: keep['%s|touch' % m.name], keep['%s|minimum' % m.name] = (t[:, l].reshape(len(rows), n).astype(np.float32) for l in (0, 1)); keep['%s|sigma' % m.name] = np.concatenate([v[1][:, 0] for v in o]).reshape(len(rows), n).astype(np.float32); keep['%s|topo' % m.name] = T[0].astype(np.float32)
            for n_ in ('dip_min', 'fastest'): E[n_] = (c.run_marker(S, n_, dict(nsig=4.)), None)
            E['dip_min, 70 back'] = (c.run_marker(S, 'dip_min', dict(nsig=4., look=70)), None)          # dip_min looks 40 samples back from the rise: too few at 18 kHz, where the answer is often the edge of the window
            E['force has risen'] = (c.run_marker(S, 'threshold', dict(nsig=4.)), None); E['fixed time 220'] = (np.full(k, 220.), None)
            if a.settings:
                K = json.load(open(a.settings)); K = K[min(K, key=lambda v: abs(K[v]['period_of_612'] - per))]; E['marker: ' + K['ft']['marker']['name']] = (c.run_marker(S, K['ft']['marker']['name'], K['ft']['marker']['settings']), None); E['ratio of variances'] = (c.rivals.rov(x, **K['ft']['rov']['settings']), None)
                if q == 0: ring = c.methods.ringing(x[::max(1, k // 2000)], S['P'][:1], per)[:2]
                E['lever model'] = (np.concatenate([c.rivals.lever(x[b:b + 8000], S['P'][b:b + 8000], ring, **K['lever_model']['settings'])[0] for b in range(0, k, 8000)]), None)
            h = {}
            for kk, (t, r) in E.items(): u = np.clip(t, 0, 610.9); i = u.astype(int); j = np.arange(k); w = u - i; h[kk] = (P[i] * (1 - w) + P[i + 1] * w + x[j, i] * (1 - w) + x[j, i + 1] * w - far).reshape(len(rows), n)
            H.append(h)
        soft = (calib.harmonic(feat.corrected(X0)[0], fw)[0] / cal['a'] < {612: .65, 300: .86, 166: .75}[m.nraw]).reshape(len(rows), n); grid = [np.unique(np.linspace(0, v - 1, 48).astype(int)) for v in (m.npix, m.nx)]; ok = np.ones_like(soft)
        for g in used: r, cc = grid[0][g // 48], grid[1][g % 48]; w = np.where(rows == r)[0]; ok[w, max(cc - cols[0][0], 0):cc - cols[0][0] + 1] = False
        o = out[m.name] = {}; print('\n%s: %d lines of %d pixels, scans displaced by %d, soft %.0f %%' % (m.name, len(rows), n, dx, 100 * soft.mean()))
        for g, mask in (('soft', soft & ok), ('stiff', ~soft & ok)):
            fl = lambda v: np.where(mask, v, np.nan) - np.nanmedian(np.where(mask, v, np.nan), 1, keepdims=True); dz = fl(T[1] - T[0]); mad = lambda v: 1.4826 * float(np.nanmedian(np.abs(v - np.nanmedian(v)))); print('  %s: topography alone changes by %.2f nm' % (g, mad(dz))); rng = np.random.default_rng(0); B = [rng.integers(0, len(rows), len(rows)) for _ in range(200)]; o[g] = dict(topography=mad(dz)); cut = np.abs(dz) < 5 * mad(dz)
            for kk in H[0]:
                dh = fl(H[1][kk] - H[0][kk]); w = cut & np.isfinite(dh) & (np.abs(dh) < 5 * mad(dh) + .1); Z = np.where(w, dz, 0.); Y = np.where(w, dh, 0.); s = np.stack([w.sum(1), Y.sum(1), Z.sum(1), (Y * Y).sum(1), (Z * Z).sum(1), (Y * Z).sum(1)])
                def st(v): N, y, z, yy, zz, yz = v; cv, vy, vz = yz / N - y * z / N ** 2, yy / N - (y / N) ** 2, zz / N - (z / N) ** 2; return cv / vy, cv / np.sqrt(vy * vz)
                v = st(s.sum(1)); b = np.array([st(s[:, q].sum(1)) for q in B]); lo, hi = np.percentile(b, [2.5, 97.5], axis=0); o[g][kk] = dict(slope=v[0], slope_ci=[lo[0], hi[0]], r=v[1], r_ci=[lo[1], hi[1]], change=mad(dh), sum=mad(dz + dh), used=float(w.sum() / mask.sum())); print('    %-22s slope %+.2f (%+.2f to %+.2f), correlation %+.3f (%+.3f to %+.3f); contact height changes by %.2f nm, sum by %.2f' % (kk, v[0], lo[0], hi[0], v[1], lo[1], hi[1], mad(dh), mad(dz + dh)), flush=True)
        if 'joint A' in H[0]: keep['%s|surface' % m.name] = (T[0] + H[0]['joint A']).astype(np.float32)
        keep['%s|soft' % m.name] = soft; json.dump(out, open(a.out, 'w'), indent=1, default=float); np.savez_compressed(a.out.replace('.json', '.npz'), **keep)

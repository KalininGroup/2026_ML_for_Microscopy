"""The colleague's network, our older fit and the best simple marker on BOTH older simulators, for both definitions of contact. Usage: python cross_test.py real.npz COLLEAGUE_WEIGHTS.pt OUT.json [--joint W.pt ...] [--n 2000] [--seed 500]"""
import argparse, itertools, json, multiprocessing as mp, numpy as np, torch, contestants as c, network

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('real'); A('colleague'); A('out'); A('--joint', nargs='*', default=[]); A('--older', default='', help='weights of his first version'); A('--n', type=int, default=2000); A('--seed', type=int, default=500); A('--cpu', type=int, default=14); A('--unseen', action='store_true'); A('--only', default=''); A('--limits', default='', help='limits.json from freeze.py'); a = ap.parse_args()
    pool = mp.get_context('fork').Pool(a.cpu); dv = 'cuda' if torch.cuda.is_available() else 'cpu'; R = dict(np.load(a.real, allow_pickle=True)); J = c.colleague.load_ensemble(a.colleague); JOLD = c.colleague_old.load_ensemble(a.older) if a.older else None; Q = {p: network.load(p, dv) for p in a.joint}; out = {}; raw = {}; limit = {p: json.load(open(a.limits))[p.split('/')[-1]]['limit'] if a.limits else 2.5 for p in Q}; torch.set_num_threads(a.cpu)
    sets = {'colleague': lambda n, s: c.colleague_set(n, s)} | ({'colleague older': lambda n, s: c.colleague_set(n, s, old=True)} if a.older else {}) | {'ours %s%s' % (nm, ' small' if sm else ''): (lambda n, s, i=i, sm=sm: c.our_set(n, s, R, i, sm)) for i, nm in enumerate(('slow', 'WM08 10kHz', 'WM08 18kHz')) for sm in (False, True) if i or not sm}
    if a.unseen: sets |= {'unseen %s' % nm: (lambda n, s, i=i: c.unseen_set(n, s, R, i)) for i, nm in enumerate(('slow', 'WM08 10kHz', 'WM08 18kHz'))}
    if a.only: sets = {k: v for k, v in sets.items() if a.only in k}
    for name, make in sets.items():
        big = 3 if 'slow' in name else 1; S, V = make(a.n * big, a.seed), make(a.n * big // 2, a.seed + 7); o = out[name] = dict(n=len(S['x'])); d = S['sm'] - S['ft']; print('\n%s: %d curves; minimum after first touch by %.1f samples (10-90 %%: %.1f-%.1f), %.1f nm' % (name, len(S['x']), np.median(d), *np.percentile(d, [10, 90]), np.median(np.abs(c.miss(S, S['sm'], 'ft')[1]))), flush=True)
        ft, fu = c.run_fit(S, pool); JR = {'colleague': c.run_colleague(J, S)}
        if not name.startswith('colleague'): JR['colleague, given turn'] = c.run_colleague(J, S, 'given')
        if a.older: JR['colleague, older'] = c.run_colleague(JOLD, S, True if name.startswith('colleague') else 'given', True)
        P = {}
        if 'E' in S: zs = c.at(S, S['ft']); raw[name + '|soft'] = np.stack([S['E'], zs - S['true'][:, 200:400].min(1)]).astype(np.float32)          # modulus (GPa) and true depth at the largest push (nm), for modulus.py
        for l, lab in enumerate(('ft', 'sm')):
            P = {m: (v[0][l], v[1][l], v[2]) for m, v in JR.items()} | {'our fit': (ft, fu, fu > 5)} | {m: v for m, v in P.items() if m.startswith('joint')}
            k, kw, b = c.tune(V, lab); E = {m: c.table(S, v[0], v[1], lab, v[2]) for m, v in P.items() if not m.startswith('joint')}; E['marker ' + k] = c.table(S, c.run_marker(S, k, kw), None, lab)
            for p, nets in Q.items(): t, u, no = c.run_joint(nets, S); q = p.split('/')[-1][:-3]; E['joint ' + q] = c.table(S, t[:, l], u[:, l], lab, u[:, l] > limit[p]); P['joint ' + q + lab] = (t[:, l], u[:, l], None)
            f = lambda t, q: float(np.median(np.abs(c.miss(q, t, lab)[1]))); best = c.rivals.tune_rov(lambda q: f(c.rivals.rov(V['x'].astype(np.float32), **q), V))[1]; extra = {'ratio of variances': c.rivals.rov(S['x'].astype(np.float32), **best)}; used = {'ratio of variances': best}
            if lab == 'ft' and S['x'].shape[1] == 612:          # the way back is needed
                z = lambda q: (q['x'].astype(np.float32), q['P'], c.ring_of(q)); b1, b2, _ = c.rivals.tune_lever([z(V)], lambda t: f(t[0], V))
                for m, w in (('lever model', b1), ('lever model, a0 as published', b2)): extra[m], has = c.rivals.lever(*z(S), **w[1]); used[m] = dict(w[1], no_solution=float(1 - has.mean()))
            for m, t in extra.items(): E[m] = c.table(S, t, None, lab); P[m] = (t, None, None)
            print('  rivals tuned on other curves of this simulator:', used)
            for m, v in list(P.items()) + [('marker', (c.run_marker(S, k, kw), None, None))]:
                if m.startswith('joint') and not m.endswith(lab): continue
                e = c.miss(S, v[0], lab); raw['|'.join((name, lab, m[:-2] if m.startswith('joint') else m))] = np.stack([e[0], e[1], np.zeros(len(v[0])) if v[1] is None else v[1]]).astype(np.float32)
            o[lab] = dict(methods=E, markers={q: [v[0], str(v[1])] for q, v in b.items()}, rivals=used); print('  ' + dict(ft='FIRST TOUCH', sm='SNAP-IN MINIMUM')[lab] + '   nm median / 90 % | samples median, share > 5 | surest 80 %: nm | kept by its own rule: nm, refused')
            for m, e in E.items(): g = lambda q: '%5.1f / %5.1f' % tuple(e[q][:2]) if e.get(q) else '      -      '; print('    %-26s %s | %4.1f %3.0f %% | %s | %s %s' % (m, g('all'), e['all'][2], 100 * e['all'][3], g('best80'), g('kept'), '%3.0f %%' % (100 * e['refused']) if 'refused' in e else ''), flush=True)
            if name.startswith(('unseen', 'colleague')):
                o[lab]['laws'] = {}; print('    by law, median nm / 90 %:')
                for q in sorted(set(S['group'])):
                    j = S['group'] == q; r = o[lab]['laws'][str(q)] = {m: [float(np.percentile(np.abs(c.miss(S, v[0], lab)[1])[j], w)) for w in (50, 90)] for m, v in P.items() if m[-2:] not in ('ft', 'sm') or m.endswith(lab)}; print('      %-8s %4d  %s' % (q, j.sum(), '  '.join('%s %.1f/%.1f' % (m, *w) for m, w in r.items())), flush=True)
        json.dump(out, open(a.out, 'w'), indent=1); np.savez_compressed(a.out.replace('.json', '.npz'), **raw)          # every curve: error in samples, in nm, uncertainty

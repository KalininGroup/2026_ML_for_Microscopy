"""Settings of the methods without training (simple marker, ratio of variances, lever model), chosen once per lever on development curves and then kept: for predict.py and for tests on curves of others.
Development curves, two kinds with equal weight: our older simulator independent.py (signals of the real size for WM0.8PTD) and the training simulator lever_sim.py, both with that lever. Score: mean of the
two median distances in nm. Usage: python settings.py real.npz waves.npz weights/settings.json [0 1 2]   (numbers: only these levers)"""
import itertools, json, math, sys, numpy as np, torch, contestants as c, lever_sim as s
LEVERS = ('slow', 'WM08 10kHz', 'WM08 18kHz')


def own_set(n, seed, R, W, i):
    """curves of lever_sim.py for one lever only, touch between samples 135 and 300"""
    g = torch.Generator('cpu').manual_seed(seed); per = float(R['%d_period' % i]); b = s.batch(n, torch.tensor(W), g, small=0. if i == 0 else 1., none=0., fixed=dict(wave=(i, i), w1=(2 * math.pi / per / 1.03, 2 * math.pi / per / .97))); ok = ((b['ft'] > 135) & (b['ft'] < 300)).numpy()
    v = {k: b[k].numpy()[ok] for k in ('x', 'P', 'z', 'ft', 'sm', 'period')}; return dict(v, name='own', true=v['z'])


if __name__ == '__main__':
    R = dict(np.load(sys.argv[1], allow_pickle=True)); W = np.load(sys.argv[2])['waves']; out = {}
    for i, name in enumerate(LEVERS):
        if len(sys.argv) > 4 and str(i) not in sys.argv[4:]: continue
        V = [c.our_set(5000 if i == 0 else 1000, 1508, R, i, i > 0), own_set(1400, 1509, R, W, i)]; ring = [c.ring_of(v) for v in V]; X = [v['x'].astype(np.float32) for v in V]; o = out[name] = dict(period_of_612=float(R['%d_period' % i]), k=float(R['%d_k' % i]), curves=[len(v['x']) for v in V])
        sc = lambda f, lab: float(np.mean([np.median(np.abs(c.miss(v, f(j), lab)[1])) for j, v in enumerate(V)]))
        for lab in ('ft', 'sm'):
            r = [(sc(lambda j: c.run_marker(V[j], m, dict(zip(g, q))), lab), m, dict(zip(g, q))) for m, g in c.MARK.items() for q in itertools.product(*g.values())]; b = min(r, key=lambda q: q[0]); v = c.rivals.tune_rov(lambda q: sc(lambda j: c.rivals.rov(X[j], **q), lab))
            o[lab] = dict(marker=dict(name=b[1], settings=b[2], nm=b[0]), rov=dict(settings=v[1], nm=v[0], range_extended=v[2]))
        best, pub, steps = c.rivals.tune_lever([(X[j], V[j]['P'], ring[j]) for j in range(2)], lambda t: float(np.mean([np.median(np.abs(c.miss(v, w, 'ft')[1])) for v, w in zip(V, t)]))); o['lever_model'] = dict(settings=best[1], nm=best[0], as_published=pub[1], as_published_nm=pub[0], range_extended=steps); print(name, json.dumps(o), flush=True)
    json.dump(out, open(sys.argv[3], 'w'), indent=1)

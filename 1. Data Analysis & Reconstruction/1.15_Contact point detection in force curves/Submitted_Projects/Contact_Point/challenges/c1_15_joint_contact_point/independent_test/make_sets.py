"""Draws the tester's sets. python make_sets.py A|B n seed out.npz   (real.npz from ../real_curves.py and real_stats.npz from measure_real.py must lie in this folder; needs numba; 4 processes). Noise, background, ringing and push are drawn from what measure_real.py and features() find on the real maps."""
import sys, numpy as np, multiprocessing as mp
import tester_sim as ts
REAL = 'real.npz'; NAME = ('slow', 'WM08 10kHz', 'WM08 18kHz')


def features(x, fw, per, Q, first):
    """the same numbers for real and simulated curves"""
    t = np.arange(ts.N); e = np.exp(-t * np.pi / Q / per); B = np.stack([np.ones(ts.N), fw / np.ptp(fw), e * np.cos(2 * np.pi * t / per), e * np.sin(2 * np.pi * t / per)], 1)[:first]
    C = x[:, :first] @ np.linalg.pinv(B).T; y = x - C[:, :1] - C[:, 1:2] * (fw / np.ptp(fw))[None]; pk = 200 + y[:, 200:340].argmax(1); r = np.arange(len(x)); dip = np.array([v[110:k].min() for v, k in zip(y, pk)]); ip = np.array([110 + v[110:k].argmin() for v, k in zip(y, pk)])
    F = np.fft.rfft(fw); df = np.fft.irfft(1j * np.arange(len(F)) * F, ts.N); G = np.stack([np.ones(100), fw[255:355], df[255:355]], 1); c = y[:, 255:355] @ np.linalg.pinv(G).T
    return dict(peak=y[r, pk], dip=dip, dip_to_peak=(pk - ip).astype(float), pulloff=np.array([v[k:].min() for v, k in zip(y, pk)]), ring=np.hypot(C[:, 2], C[:, 3]), slope=np.hypot(c[:, 1], c[:, 2]), noise=(x[:, :first] - C @ B.T).std(1), width=(y > .5 * y[r, pk][:, None]).sum(1).astype(float)), y


def levers():
    R = np.load(REAL, allow_pickle=True); S = np.load('real_stats.npz'); o = []
    for i in range(3):
        g = lambda k: R['%d_%s' % (i, k)]; per = float(g('period')); Q = (16, 60, 45)[i]; first = (125, 150, 150)[i]; fw = g('fw').astype(float); f, y = features(g('x0').astype(float), fw, per, Q, first)
        cut = (.6, .9, .75)[i] * float(g('a')) ; soft = f['slope'] < cut
        o.append(dict(name=NAME[i], fw=fw, P=g('P').astype(float), k=float(g('k')), period=per, nraw=int(g('nraw')), nm=float(g('nm')), Q=((10, 25), (35, 100), (25, 100))[i], ar=ts.ar(S['%d_ac' % i]), sd=S['%d_sd' % i], bg=S['%d_bg' % i], first=first, Qf=Q, soft=soft, f=f, y=y, a=float(g('a'))))
    return o


def lu(r, a, b): return float(np.exp(r.uniform(np.log(a), np.log(b))))


def draw(r, i, L, soft, law='general'):
    """parameters of one curve inside what the real samples and probes can be"""
    c = dict(k=L['k'], period=L['period'] * r.uniform(.98, 1.02), Q1=lu(r, *L['Q']), Q2=lu(r, 15, 60), opt=r.uniform(2.5, 4), R=lu(r, *((8, 25), (7, 15), (7, 15))[i]), angle=r.uniform(12, 30), E=lu(r, *((1, 15), (10, 200), (10, 200))[i]) if soft else lu(r, 700, 5000), W=lu(r, *(((.04, .1), (.025, .06), (.006, .02)) if soft else ((.004, .015), (.006, .02), (.003, .01)))[i]),
             z0=r.uniform(.3, .5), H=lu(r, .03, .3), es=0. if r.random() < .5 else lu(r, .02, 1.), film=0., ea=1 + r.normal() * .015, ephi=r.normal() * .3, age=r.uniform(0, .5) if soft else r.uniform(*((1, 5), (.5, 2.5), (.2, 1.5))[i]), tage=lu(r, 5, 60), neck=lu(r, 15, 100) if soft else lu(r, *((10, 60), (3, 15), (2, 8))[i]), cv=L['k'] * L['period'] / 2 / np.pi * (lu(r, .05, .6) if soft else lu(r, .3, 4)), ct=L['k'] * L['period'] / 2 / np.pi * lu(r, .3, 3), law='cone')
    t = lu(r, 1, 10); c['tau'] = [t, 8 * t, 64 * t]; b = (r.uniform(.05, 1.) if soft else r.uniform(0, .1)) * r.dirichlet([2, 2, 2]); c['g'] = list(b)
    if law == 'film': c['film'] = lu(r, 20, 400)
    elif law == 'dmt': c.update(law='dmt', age=0., es=0., g=[0., 0., 0.])
    elif law == 'hertz': c.update(law='hertz', age=0., es=0., neck=0., g=[0., 0., 0.])
    elif law == 'power': c.update(law='power', dref=lu(r, 5, 60) if soft else lu(r, .5, 3), m=r.uniform(1, 2.3), zeta=lu(r, .4, 3), es=0., age=0.)
    if law in ('dmt', 'hertz', 'power'): c['cv'] *= .1; c['ct'] *= .1          # nearly the published models: little loss in the contact
    return c


# ten consecutive curves of one material: 3 general, 2 film, 2 dmt, 2 power, 1 hertz
MIX = ('general', 'film', 'dmt', 'power', 'general', 'film', 'dmt', 'power', 'general', 'hertz')


def one(job):
    kind, i, seed, soft, law = job; L = LV[i]; r = np.random.default_rng(seed)
    for attempt in range(40):
        c = draw(r, i, L, soft, law); pool = np.flatnonzero(L['soft'] == soft); tgt = L['f']['peak'][r.choice(pool)] * r.uniform(.85, 1.15); bgp = r.choice(pool); extra = dict(noise=1.)
        if kind: import outside; c, tgt, extra = outside.change(kind, c, tgt, r, L)
        P = L['P']; c['zs'] = ts.solve_height(c, P, tgt) if 'depth' not in extra else P.min() + extra['depth'] * np.ptp(P); q = ts.simulate(c, P)
        if q is None or not 60 < q['ft'] < 305: continue
        q['bg'] = L['bg'][bgp] * r.uniform(.8, 1.2); q['sd'] = r.choice(L['sd']); raw, x = ts.measure(q, L, r, extra.get('noise', 1.))
        if abs(q['x']).max() > 1e4 or not np.isfinite(x).all(): continue
        return dict(x=x, clean=q['x'].astype(np.float32), true=(q['z'] - c['zs']).astype(np.float32), ft=q['ft'], sm=q['sm'], pk=q['pk'], touches=q['touches'], lam=q['lam'], lever=i, soft=soft, E=c['E'], depth=-float(q['gap'][q['pk']]), period=extra.get('period', L['period']), raw=L['nraw'], k=c['k'], attempts=attempt + 1, kind=kind or 'A', law=law, par=c, seed=seed, sdn=q['sd'] * extra.get('noise', 1.))
    return None


def jobs(which, n, seed):
    if which == 'A': return [('', i, seed * 100000 + i * 10000 + j, j % 2 == 0, MIX[j // 2 % 10]) for i in range(3) for j in range(n)]
    import outside; return [(k, j % 3, seed * 100000 + m * 10000 + j, j % 6 < 3, 'general') for m, k in enumerate(outside.KINDS) for j in range(n)]


def save(path, out):
    import json; keys = [k for k in out[0] if k != 'par']; np.savez_compressed(path, par=np.array([json.dumps(q['par']) for q in out]), **{k: np.array([q[k] for q in out]) for k in keys})


if __name__ == '__main__':
    which, n, seed, path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; LV = levers()
    with mp.get_context('fork').Pool(4) as p: o = p.map(one, jobs(which, n, seed), chunksize=10)
    ok = [q for q in o if q]; print(which, len(ok), 'curves of', len(o), '; mean attempts %.2f' % np.mean([q['attempts'] for q in ok])); save(path, ok)

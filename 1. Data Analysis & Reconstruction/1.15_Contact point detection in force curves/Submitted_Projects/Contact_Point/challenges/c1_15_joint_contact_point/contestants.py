"""The methods that are compared, each used as its author meant it, and the two older simulators with both labels. The colleague's and our older files are imported unchanged; where a simulator does not
give out what is needed (the noise-free curve), one line is added to its source text in memory and the script stops if that line is no longer there."""
import inspect, itertools, os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); CH = os.environ.get('C115_OURS', os.path.dirname(HERE)); JO = os.environ.get('C115_COLLEAGUE', os.path.join(os.path.dirname(HERE), 'c1_15_contact_point_detection'))
sys.path[:0] = [CH + '/c1_13_15_wavemode_report', CH + '/c1_13_force_segmentation/forcelib', CH + '/c1_15_contact_point', HERE]
import independent, methods, network, rivals
def _module(name, folder):
    import importlib.util; q = importlib.util.spec_from_file_location(name, os.path.join(folder, 'contact_point_detection.py')); m = importlib.util.module_from_spec(q); sys.modules[name] = m; q.loader.exec_module(m); return m
colleague = _module('colleague_new', JO) if os.path.exists(JO + '/contact_point_detection.py') else None          # only the rows of his network need his folder
colleague_old = _module('colleague_older', os.environ['C115_COLLEAGUE_OLDER']) if 'C115_COLLEAGUE_OLDER' in os.environ else None          # his version 0842d56 (two outputs); his first version, b299691, only for a second row
N, L = 612, 320


def patched(module, name, *subs):
    code = inspect.getsource(getattr(module, name))
    for a, b in subs: assert code.count(a) == 1, a; code = code.replace(a, b)
    ns = dict(vars(module)); exec(code, ns); return ns[name]

_colleague = colleague and patched(colleague, 'simulate', ("k=(k * scale)[:, 0].astype(np.float32))", "k=(k * scale)[:, 0].astype(np.float32), period=2 * np.pi / w0[:, 0], Q=(mass * w0 / gam)[:, 0], h=h_of_t(t, A, jit))"))
_colleague_old = colleague_old and patched(colleague_old, 'simulate', ('    ph = 2 * np.pi * t / P0\n', '    clean = F.copy()\n    ph = 2 * np.pi * t / P0\n'), ('    F *= np.exp(rng.uniform(np.log(0.3), np.log(3), n))[:, None]\n', '    sc = np.exp(rng.uniform(np.log(0.3), np.log(3), n))[:, None]; F *= sc\n'),
                ('fam, A[:, 0].astype(np.float32)', 'fam, A[:, 0].astype(np.float32), dict(clean=clean, k=(k * sc)[:, 0], period=1 / f0[:, 0], Q=np.pi * tau[:, 0] * f0[:, 0], h=h)'))
_ours = patched(independent, 'simulate', ('true=z_[ok]', 'clean=x_[ok], k=k[ok], per=2 * np.pi / w1[ok], true=z_[ok]'), ('A = r.uniform(.3, 8, n)', "A = r.uniform(*lv.get('A', (.3, 8)), n)"))


def snap_min(x, ft, end):
    """lowest noise-free deflection between first touch and the largest push"""
    i = np.arange(x.shape[1])[None]; a = np.floor(ft)[:, None]; pk = np.where((i >= a) & (i < end), x, -np.inf).argmax(1)[:, None]; return np.maximum(np.where((i >= a) & (i <= pk), x, np.inf).argmin(1), ft)

def colleague_set(n, seed, families=None, old=False):
    """his curves with a contact between samples 135 and 300, the range in which our older fit searches, with his own two labels. x = force / k (nm), z = height of the lever. old=True: his first simulator"""
    F, tc, fam, A, e = (_colleague_old if old else _colleague)(n, np.random.RandomState(seed), families, 0.); tc = np.nan_to_num(tc, nan=-1.); ok = (tc > 135) & (tc < 300); F, tc, fam = F[ok], tc[ok], fam[ok]; e = {k: v[ok] for k, v in e.items()}; h = np.broadcast_to(e['h'], F.shape)
    if old: t = np.arange(L)[None]; i = np.where((t >= tc[:, None]) & (t <= 306), e['clean'], np.inf).argmin(1); sm = np.maximum(i, tc)
    else: sm = e['tdip']
    return dict(name='colleague', F=F, x=F / e['k'][:, None], P=h, true=h, ft=tc, sm=sm, period=e['period'], Q=e['Q'], group=fam, shift=0, raw=None)

SMALL = {300: dict(A=(.4, 2.5), D=(8, 16), extra=1.5), 166: dict(A=(.1, .7), D=(3, 7), extra=.5)}

def our_set(n, seed, R, i, small=False):
    """curves of independent.py for the lever of real map i (real.npz). small = attraction and push brought to the size of the real curves of WM0.8PTD (ranges of why_new_probe.py)"""
    g = lambda k: R['%d_%s' % (i, k)]; slow = int(g('nraw')) == N; lv = dict(a=float(g('a')), phi=float(g('phi')), k=float(g('k')), period=float(g('period')), q=(10, 60) if slow else (30, 130), D=(10, 120) if slow else (5, 40), extra=15 if slow else 5, raw=int(g('nraw')), noise=.073 if slow else .037)
    if small: lv |= SMALL[int(g('nraw'))]
    fw = g('fw').astype(float); S = _ours(n, seed, fw, lv); m = len(S['x']); P = np.broadcast_to(S['P'], (m, N)); return dict(name='ours', x=S['x'], z=S['z'], P=S['z'] - S['x'], fw=fw, k=lv['k'], true=S['true'], ft=S['tt'], sm=snap_min(S['clean'], S['tt'], 330), period=np.full(m, lv['period']), raw=np.full(m, lv['raw']), group=np.array([['2-10 MPa', '10-50', '50-300', 'stiffer'][j] for j in np.digitize(S['E'], (.01, .05, .3))]), shift=306 - int(P[0].argmin()), E=S['E'])


def unseen_set(n, seed, R, i):
    """curves of unseen_sim.py (laws absent from every training) for the lever of real map i, with the real sizes of pull and push"""
    import lever_sim, unseen_sim; g = lambda k: R['%d_%s' % (i, k)]; w = lever_sim.fine(g('fw').astype(float), float(g('a')), float(g('phi'))); fw = np.roll(g('fw').astype(float), 306 - int((g('P')).argmin())); pp = float(w.max())
    S = unseen_sim.curves(4 * n, [dict(wave=w, k=float(g('k')), period=float(g('period')), q=(10, 60) if i == 0 else (30, 130), D=(.02 * pp, .5 * pp), noise=.073 if i == 0 else .02, pull=(8., 3., 1.)[i], peak=(27., 10.4, 3.9)[i])], seed); m = len(S['x'])
    return dict(name='unseen', x=S['x'], P=S['P'], fw=fw, k=float(g('k')), true=S['true'], ft=S['ft'], sm=snap_min(S['clean'], S['ft'], 330), period=S['period'], raw=S['raw'], group=np.array(unseen_sim.LAWS)[S['law']], shift=0, E=S['E'])


def miss(S, t, label):
    """(samples, nm): distance in time, and in height between the estimate and the true point (tip height in our simulators, height of the lever in the colleague's, where the tip is not simulated)"""
    T = S['true']; a = np.arange(len(T)); at = lambda v: (lambda u, i: T[a, i] * (1 - u + i) + T[a, i + 1] * (u - i))(*(lambda u: (u, u.astype(int)))(np.clip(v, 0, T.shape[1] - 1.001))); return t - S[label], at(t) - at(S[label])

def at(S, t): u = np.clip(t, 0, S['true'].shape[1] - 1.001); i = u.astype(int); a = np.arange(len(u)); return S['true'][a, i] * (1 - u + i) + S['true'][a, i + 1] * (u - i)

# ------------------------------------------------------------------ the methods: each returns position (samples of the curve as given) and uncertainty (samples, larger = less sure)
def run_colleague(nets, S, own=True, old=False):
    """his pipeline: (first touch, minimum), uncertainty of both, refused by his rule. own=True: his removal of the free wave and his alignment from the raw deflection; 'given': the stored free wave is removed and
    the turning point is told, so that nothing but the network is judged. On his own curves both steps are already done. old=True: his first version, one output for both"""
    j = colleague_old if old else colleague
    if S['name'] == 'colleague': F, sh = S['F'], 0
    elif own == 'given': sh = -S['shift']; F = np.ascontiguousarray((np.roll(S['x'], -sh, 1) * S['k']).astype(np.float32)[:, :L])
    else: V = ((S['x'] + S['fw'][None]) * S['k']).astype(np.float32); R, far = j.remove_free_wave(V); F, close = j.align(R, far); sh = int(round(close - N / 2)); F = np.ascontiguousarray(F[:, :L])
    m = j.ml_predict(nets, F); lim = COLLEAGUE_LIMIT['old' if old else 'new']; flag = (m['p_none'] >= .5) | (m['total_std'] > lim) | (m['multi'] > .25); u = lambda q: m['total_std' + q] + 100 * (m['p_none'] >= .5) + 10 * m['multi' + q]
    return ((m['cp'] + sh,) * 2, (u(''),) * 2, flag) if old else ((m['cp'] + sh, m['cp_dip'] + sh), (u(''), u('_dip')), flag)

COLLEAGUE_LIMIT = dict(old=5.4, new=4.3)          # from his two cp_cnn_ensemble_flags.json

def run_joint(nets, S, known=True):
    sh = S['shift']; T = lambda v: torch.tensor(np.roll(v, sh, 1) if sh else np.asarray(v)); dv = next(nets[0].parameters()).device; off = S['name'] == 'colleague' or not known
    inp = network.prepare(T(S['x']).to(dv), *([None] * 3 if off else [T(S['P']).to(dv), torch.tensor(S['period']), torch.tensor(S['raw'])])); m, s, no = network.predict(nets, inp); return (m - sh).cpu().numpy(), s.cpu().numpy() + 100 * (no.cpu().numpy() >= .5), no.cpu().numpy()

def ring_of(S):
    """period and quality factor of the lever: found in the curves themselves; on the colleague's curves, where each has its own, the true ones"""
    return (S['period'], np.clip(S['Q'], 5, 200)) if S['name'] == 'colleague' else methods.ringing(S['x'].astype(np.float32), S['P'], float(np.median(S['period'])))[:2]

def _fit(q):
    torch.set_num_threads(1); x, z, ring = q; return methods.first_touch(x, z, ring)[:2]

def run_fit(S, pool):
    """our older method. The colleague's curves ring each at its own period: the true period and damping are given to the fit, curve by curve (an advantage)"""
    x, z = S['x'].astype(np.float32), (S['P'] + S['x']).astype(np.float32)
    if S['name'] == 'colleague': J = [(x[i:i + 1], z[i:i + 1], (float(S['period'][i]), float(np.clip(S['Q'][i], 5, 200)))) for i in range(len(x))]
    else: ring = ring_of(S); J = [(x[i:i + 25], z[i:i + 25], ring) for i in range(0, len(x), 25)]
    o = pool.map(_fit, J, chunksize=2); return np.concatenate([q[0] for q in o]), np.concatenate([q[1] for q in o])

MARK = dict(dip_min=dict(nsig=(1.5, 2, 3, 4, 6), look=(20, 40, 70)), dip_onset=dict(nsig=(1.5, 2, 3, 4, 6), look=(20, 40, 70)), fastest=dict(nsig=(1.5, 2, 3, 4, 6), look=(20, 40, 70), w=(3, 5, 9)), threshold=dict(nsig=(2, 3, 4, 6)), hertz_fit=dict(step=(2,)))

def run_marker(S, name, kw): return methods.APPROACH[name](S['x'].astype(np.float32), (S['P'] + S['x']).astype(np.float32), **kw).astype(float)

def tune(V, label):
    """the best simple marker and its settings on separate curves of the SAME simulator (an advantage for the markers): lowest median distance in nm"""
    best = {}
    for k, g in MARK.items(): best[k] = min(((float(np.median(np.abs(miss(V, run_marker(V, k, q), label)[1]))), q) for q in (dict(zip(g, v)) for v in itertools.product(*g.values()))), key=lambda q: q[0])
    k = min(best, key=lambda q: best[q][0]); return k, best[k][1], {q: v for q, v in best.items()}


def threshold(nets, left=None, n=20000, seed=777, tol=3., target=.05):
    """The colleague's way to set the limit for a refusal: on fresh training-like curves (mixed families, seed not used in training) the largest expected error for which at most 5 % of the curves kept are wrong
    by more than 3 samples in the first touch. Returns the limit, the share kept, and how often the truth lies within one and two times the expected error"""
    import lever_sim, leftover, train; dv = next(nets[0].parameters()).device; g = torch.Generator('cpu').manual_seed(seed); w, l = left; X, T = (v.to(dv) for v in train.mix(n, torch.tensor(np.load(w)['waves']), g, .35, left=torch.tensor(leftover.load(l))));          # drawn on the CPU: the same curves on every machine
    m, s, no = network.predict(nets, X, 2048)
    ok = (T[:, 0] >= 0) & (no[:, 0] < .5); e = (m - T).abs()[:, 0]; bad = (e > tol) | ~ok; u = s[:, 0] + 100 * (no[:, 0] >= .5); q = u.argsort(); rate = bad[q].float().cumsum(0) / torch.arange(1, n + 1, device=dv)[:len(q)]; good = (rate[20:] <= target).nonzero(); k = int(good.max()) + 20 if len(good) else 0; return dict(limit=float(u[q[k]]), kept=k / len(q), wrong_all=float(bad[ok].float().mean()), within=[float((e <= f * s[:, 0])[ok].float().mean()) for f in (1, 2, 3)], expected_over_true=float(s[ok, 0].mean() / e[ok].mean()))


def table(S, t, u, label, flag=None):
    """median and 90 % distance, share wrong by more than 5 samples: all curves, the surest 80 % and 60 % by the method's own uncertainty, and the curves its own rule keeps"""
    s, h = (np.abs(v) for v in miss(S, t, label)); f = lambda q: [float(np.median(h[q])), float(np.percentile(h[q], 90)), float(np.median(s[q])), float((s[q] > 5).mean())] if q.sum() > 9 else None; o = dict(all=f(np.ones(len(s), bool)))
    if u is not None: r = np.argsort(np.argsort(u, kind='stable')) / len(u); o.update(best80=f(r < .8), best60=f(r < .6))
    if flag is not None: o.update(kept=f(~flag), refused=float(flag.mean()))
    return o

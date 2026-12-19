"""Independent control of the crop result (review of 17 Dec 2026, Claude; CPU, one thread).

Different estimator from the paired engine: the frozen Task 2 fitter (src/chid, level 'hard') with its posterior
decision rule. Official forward model, no noise, official pseudo-experiment axes. Same noiseless settings as
study/noiseless.py (T 11.6 K, modulation 1 mV, total f + c spectrum, nearest row). Survey = |bias| <= 40 mV,
gate -32..32 V. Crops = 17 consecutive gate columns at the four touching gate ranges x four bias half-widths.
Usage: crop_frozen.py RELEASE_DIR SPECTRUM OUT.jsonl [budget_seconds]
"""
import sys, os, json, time
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(k, '1')
REL, WHICH, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BUDGET = float(sys.argv[4]) if len(sys.argv) > 4 else float("inf")
T0 = time.time()
sys.path.insert(0, REL + '/src')
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import nuisance_off, make_pseudo, Grid
from chreal.library import Library, add_qmc, add_run
from chid.fit import Fitter
from chid.posterior import library, log_post, near_matrix, decide, KAPPA


def item(which):
    if which == 'qmc':
        e = Library(names=[]); add_qmc(e); return e.cascade(0)
    if which == 'ipt105':
        e = Library(names=[]); add_run(e, os.path.join(REL,'offgrid','ipt_105_60_80.npz'), 'ipt105', 1.05, 6., .8)
        return e.cascade(0)
    t = {'ipt104': 1.04, 'ipt106': 1.06}[which]
    lib = Library()
    j = np.flatnonzero(np.isclose(lib.labels(), [t, 6, .8]).all(1)); assert len(j) == 1
    return lib.cascade(int(j[0]))


def render(which):
    p = nuisance_off()
    p.update(T_exp=11.6, V_mod=1., sigma_E=0., dE0=0., gamma_tip=0., r_cf=1., sigma_nu=0., c_nl=0., V_set=-75.,
             I_set=-.55, V_cnp=0., dV_per_nu=9.5, kappa=0., c1=0., c2=0.)
    ref = ch.load_pseudo(ch.pseudo_ids('dev')[0], 'dev')
    v = np.asarray(ref['bias'], float); g = np.asarray(ref['gate'], float)
    B = make_pseudo(item(which), p, Grid(v, g), np.random.default_rng(42), max_nu_gap=.151, clip_gate=False, noise=False)
    Z = np.asarray(B['didv'], float)
    return Z, v, g


names, P = library(); cands, near, exact = near_matrix(P)
TH = np.array([p[0] for p in P])


def predict(fitter, Z, v, g):
    r = fitter.run(Z, v, g)
    lp = log_post(r['chi2'], names, r['npix'], KAPPA)
    pred, pnear, post = decide(lp, P, cands, near, exact, 'near')
    c = np.array([min(r['chi2'][n].values()) for n in names])
    k = int(np.argmin(c))
    other = c[np.abs(TH - TH[k]) > 1e-9].min()
    return dict(pred=[float(x) for x in pred], p_near=float(pnear), map=[float(x) for x in P[k]],
                chi2pp=float(c[k] / r['npix']), rel_gap_other_angle=float((other - c[k]) / c[k]), npix=int(r['npix']))


done = set()
if os.path.exists(OUT):
    for s in open(OUT):
        d = json.loads(s)
        if d['spectrum'] == WHICH: done.add(d['crop'])
Z, v, g = render(WHICH)
assert np.isfinite(Z[:, (g >= -32) & (g <= 32)]).all()
jobs = [('official_full', np.ones(len(v), bool), np.ones(len(g), bool))]
jobs.append(('survey', np.abs(v) <= 40, (g >= -32) & (g <= 32)))
for hw in (40, 30, 20, 10):
    for left in (-32, -16, 0, 16):
        jobs.append((f'b{hw}_g{left}', np.abs(v) <= hw, (g >= left) & (g <= left + 16)))
fitter = Fitter('hard')
with open(OUT, 'a') as fh:
    for name, mb, mg in jobs:
        if name in done: continue
        if time.time() - T0 > BUDGET: print('budget reached before', name); break
        if name == 'official_full' and not np.isfinite(Z).all():
            continue
        t = time.time()
        d = predict(fitter, Z[np.ix_(mb, mg)], v[mb], g[mg])
        d.update(spectrum=WHICH, crop=name, n_bias=int(mb.sum()), n_gate=int(mg.sum()), seconds=round(time.time() - t, 2))
        fh.write(json.dumps(d) + '\n'); fh.flush()
        print(name, d['pred'], 'map', d['map'], 'gap', round(d['rel_gap_other_angle'], 5), d['seconds'], 's', flush=True)
print('elapsed', round(time.time() - T0, 1))

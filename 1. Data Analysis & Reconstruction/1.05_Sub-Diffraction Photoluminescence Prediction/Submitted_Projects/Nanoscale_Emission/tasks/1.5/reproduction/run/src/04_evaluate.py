"""Held-out optical evaluation on matched column-block and row-block spatial holdouts, then the all-data fit.

For every fold the model functions receive the brightness of the training pixels only. Scores are computed
here, afterwards, from the measured 22 x 40 image, in optical counts."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '1')
import json, time
import numpy as np
from multiprocessing import Pool
import plb, model

reg = dict(np.load(plb.OUT / 'registered.npz')); trace = dict(np.load(plb.OUT / 'trace_features.npz'))   # eager: safe across forked workers
Y = reg['roi'].ravel().astype(float)
C, VALID = model.build_canvas(reg, trace, 'kpfm')
C_TOPO, _ = model.build_canvas(reg, trace, 'topo')
FWD = plb.Forward()
SPLITS = model.outer_splits()
NOMINAL = dict(tx=0.0, ty=0.0, phi_deg=0.0, m=1.0)

def run_fold(k):
    s = SPLITS[k]; tr = s['train']; yt = Y[tr]
    t0 = time.time()
    pred, meta = {}, {}
    pred['baseline_fixed'] = model.baseline_fixed(reg['topo_flat_nm'], yt, tr)
    oo, kern = model.optical_only(yt, tr); pred.update(oo); meta['gp_kernel'] = kern
    r = model.fit_predict(FWD, C, yt, tr, arms=('height', 'height_auto', 'auto', 'channels', 'trend'))
    pred.update(r['pred']); meta.update(r['meta'])
    rt = model.fit_predict(FWD, C_TOPO, yt, tr, arms=('height',))
    pred['height_topo'] = rt['pred']['height']; meta['height_topo'] = dict(theta=rt['meta']['theta'], sigma_um=rt['meta']['sigma_um'], order=rt['meta']['order'])
    rn = model.fit_predict(FWD, C, yt, tr, arms=('height',), theta=NOMINAL, sigma=model.CFG['psf_sigma_um'])
    pred['height_nominal'] = rn['pred']['height']
    meta['seconds'] = time.time() - t0
    return s['name'], pred, meta

def rmse(e): return float(np.sqrt(np.mean(e ** 2))) if e.size else float('nan')

if __name__ == '__main__':
    t0 = time.time()
    with Pool(2) as pool: res = pool.map(run_fold, range(len(SPLITS)))
    arms = list(res[0][1].keys())
    oof = {ax: {a: np.full(880, np.nan) for a in arms} for ax in ('cols', 'rows')}
    foldmeta = {}
    for (name, pred, meta), s in zip(res, SPLITS):
        foldmeta[name] = meta
        for a in arms: oof[s['axis']][a][s['test']] = pred[a][s['test']]
    # all-data fit with the frozen procedure (for the delivered map; not used for any score)
    allmask = np.ones(880, bool)
    final = model.fit_predict(FWD, C, Y, allmask, arms=('height', 'height_auto', 'auto', 'channels', 'trend'), want_fine=True)
    th, sg = final['meta']['theta'], final['meta']['sigma_um']
    sup_afm = FWD.support(plb.afm_mask(), th, sg); sup_kpfm = FWD.support(reg['kpfm_valid'], th, sg)
    cls = np.where(sup_afm >= 0.9, 'supported', np.where(sup_kpfm >= 0.9, 'edge_kpfm_height_only', 'edge_extrapolated'))
    groups = {'all': allmask, 'supported': cls == 'supported', 'edge': cls != 'supported',
              'edge_kpfm_height_only': cls == 'edge_kpfm_height_only', 'edge_extrapolated': cls == 'edge_extrapolated'}
    scores = {}
    for ax in ('cols', 'rows'):
        scores[ax] = {}
        for a in arms:
            e = oof[ax][a] - Y
            scores[ax][a] = {g: rmse(e[m]) for g, m in groups.items()}
            scores[ax][a]['per_fold'] = [rmse(e[s['test']]) for s in SPLITS if s['axis'] == ax]
            scores[ax][a]['bias'] = float(e.mean()); scores[ax][a]['mae'] = float(np.abs(e).mean())
    scores['pooled'] = {a: {g: float(np.sqrt(np.mean([scores[ax][a][g] ** 2 for ax in ('cols', 'rows')]))) for g in groups} for a in arms}
    # paired block bootstrap of the difference to the height-only arm (4 x 4 pixel blocks, both splits pooled)
    rng = np.random.default_rng(15)
    blk = (model.RR // 4) * 10 + model.CCOL // 4; ids = np.unique(blk)
    members = [np.flatnonzero(blk == b) for b in ids]
    def boot(a, ref, n=2000):
        d = np.concatenate([(oof[ax][a] - Y) ** 2 - (oof[ax][ref] - Y) ** 2 for ax in ('cols', 'rows')])
        base = np.concatenate([(oof[ax][ref] - Y) ** 2 for ax in ('cols', 'rows')])
        mem2 = [np.concatenate([m, m + 880]) for m in members]
        out = []
        for _ in range(n):
            pick = np.concatenate([mem2[i] for i in rng.integers(0, len(mem2), len(mem2))])
            out.append(np.sqrt(max((base[pick] + d[pick]).mean(), 0)) - np.sqrt(base[pick].mean()))
        return [float(np.percentile(out, q)) for q in (2.5, 50, 97.5)]
    paired = {a: dict(delta_rmse_vs_height=scores['pooled'][a]['all'] - scores['pooled']['height']['all'], ci95=boot(a, 'height')) for a in arms if a != 'height'}
    paired_base = {a: dict(delta_rmse_vs_baseline=scores['pooled'][a]['all'] - scores['pooled']['baseline_fixed']['all'], ci95=boot(a, 'baseline_fixed')) for a in arms if a != 'baseline_fixed'}
    # noise floor of the scored image: Poisson counts in the raw image propagated through the crop operator
    floor = float(np.sqrt(((reg['W'] ** 2) @ reg['raw'].ravel()).mean()))
    out = dict(cfg=model.CFG, n_pixels=880, roi_sd=float(Y.std()), poisson_floor_counts=floor, groups={g: int(m.sum()) for g, m in groups.items()},
               scores=scores, paired_vs_height=paired, paired_vs_baseline=paired_base, folds=foldmeta,
               final=final['meta'], seconds=time.time() - t0, archived_row_block_height_only=70.57)
    plb.dump(out, plb.OUT / 'evaluation.json')
    proj = {a: final['pred'][a] for a in final['pred']}
    np.savez_compressed(plb.OUT / 'predictions.npz', y=Y, support_afm=sup_afm, support_kpfm=sup_kpfm, cls=cls,
                        **{f'oof_{ax}_{a}': oof[ax][a] for ax in oof for a in arms},
                        final_trend_mean=final['trend']['mean'], final_trend_sd=final['trend']['sd'],
                        **{f'final_proj_{a}': v for a, v in proj.items()}, **{f'final_fine_{a}': v for a, v in final['fine'].items()})
    print(f"ROI sd {Y.std():.2f}  Poisson floor {floor:.2f}  groups {out['groups']}")
    print(f"{'arm':18s} {'cols':>7s} {'rows':>7s} {'pooled':>7s} {'supp':>7s} {'edge':>7s}   d vs height [95% CI]")
    for a in arms:
        p = paired.get(a)
        print(f"{a:18s} {scores['cols'][a]['all']:7.2f} {scores['rows'][a]['all']:7.2f} {scores['pooled'][a]['all']:7.2f} {scores['pooled'][a]['supported']:7.2f} {scores['pooled'][a]['edge']:7.2f}   "
              + (f"{p['delta_rmse_vs_height']:+6.2f} [{p['ci95'][0]:+.2f}, {p['ci95'][2]:+.2f}]" if p else ''))
    for n, m in foldmeta.items():
        print(n, m['order'], {k: round(v, 3) for k, v in m['theta'].items()}, 'sigma', round(m['sigma_um'], 3), 'height_auto', m['height_auto']['pick'], 'auto', m['auto']['pick'], 'trend', m['trend']['kernel'], f"{m['seconds']:.0f}s")
    print('final', final['meta']['order'], final['meta']['theta'], final['meta']['sigma_um'], final['meta']['height_auto']['pick'], final['meta']['auto']['pick'], final['meta']['trend'])

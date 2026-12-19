"""Selector trained on wide held-out fits for (nearly) all train images.
Usage: python sel_trainall.py '<train fits glob>' '<test fits glob>' [--final]
  1. builds rows from the train fits, runs 5-fold CV grouped by image (held-out train images only)
  2. compares against the CURRENT pipeline (narrow fits, selector CV) on the same images
  3. with --final: trains on all train images, picks a fit for every test image, writes test_preds_wide.pkl
Test labels are never read here."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from predict import load_templates, meta
from assemble import assemble
from feat_lib import *
trg, teg = sys.argv[1], sys.argv[2]; FINAL = '--final' in sys.argv
F = BASE + NEW
tm = {t.id: t for t in load_templates(meta[meta.split == 'train'].id.tolist())}
W = {}
for f in sorted(glob.glob(trg)): W.update(pickle.load(open(f, 'rb')))
print('train queries', len(W), 'with fits', sum(1 for v in W.values() if v), flush=True)
rows = []
for sid, fits in W.items():
    if fits: rows += make_rows(sid, fits, tm)
D = add_derived(pd.DataFrame(rows)); D = D[D.rms.notna()].copy()
D['rel'] = D.rms - D.groupby('sid').rms.transform('min'); D['y'] = np.log(D.rel + 0.01)
def rep(name, s):
    x = s.rms.values; print('%-46s n=%d mean %.3f median %.3f <0.1 %.3f <0.2 %.3f >0.3 %.3f' % (name, len(x), x.mean(), np.median(x), (x < .1).mean(), (x < .2).mean(), (x > .3).mean()), flush=True)
mk = lambda: HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_depth=6, min_samples_leaf=20, random_state=0)
rep('oracle (best of wide fits)', D.loc[D.groupby('sid').rms.idxmin()])
p = np.zeros(len(D))
for a, b in GroupKFold(5).split(D, groups=D.sid): p[b] = mk().fit(D.iloc[a][F], D.iloc[a].y).predict(D.iloc[b][F])
D['p'] = p; sel = D.loc[D.groupby('sid').p.idxmin()]; rep('NEW wide selector, CV, all train queries', sel)
old = pd.read_pickle('sel_all.pkl'); old['rel'] = old.rms - old.groupby('sid').rms.transform('min'); po = np.zeros(len(old))
for a, b in GroupKFold(5).split(old, groups=old.sid): po[b] = mk().fit(old.iloc[a][F], np.log(old.iloc[a].rel + 0.01)).predict(old.iloc[b][F])
old['p'] = po; so = old.loc[old.groupby('sid').p.idxmin()]; rep('CURRENT narrow selector, CV (its own queries)', so)
common = set(sel.sid) & set(so.sid); print('queries in both:', len(common))
rep('NEW   on the common queries', sel[sel.sid.isin(common)]); rep('CURRENT on the common queries', so[so.sid.isin(common)])
if not FINAL: sys.exit()
T = {}
for f in sorted(glob.glob(teg)): T.update(pickle.load(open(f, 'rb')))
print('test queries', len(T), 'with fits', sum(1 for v in T.values() if v), flush=True)
trows = []
for sid, fits in T.items():
    if fits: trows += make_rows(sid, fits, tm)
E = add_derived(pd.DataFrame(trows)); model = mk().fit(D[F], D.y); E['pred'] = model.predict(E[F])
best = E.loc[E.groupby('sid').pred.idxmin()]; out = []
for _, r in best.iterrows():
    f = T[r.sid][int(r.fi)]; pr = assemble(tm[f['T']], f['m'], f['a'], f['b'])
    out.append(dict(id=r.sid, L=pr['L'], A=pr['A'], els=pr['els'], fr=[list(map(float, x)) for x in pr['fr']], template=f['T']))
pickle.dump(out, open('test_preds_wide.pkl', 'wb')); print('wrote test_preds_wide.pkl for', len(out), 'of', len(T), 'test images')

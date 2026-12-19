"""Cross-held-out intensity agreement diagnostic, not independently verified labels."""
import json
from pathlib import Path
import numpy as np,pandas as pd
import sys
sys.path.insert(0,'batch21')
import graph_eval as g
from structure import load,factors
O=Path('batch23');atoms=load(g.B)
df=pd.read_csv(O/'structure_observations.csv');fr=pd.read_csv(O/'frame_results.csv')
def score(t,y,I,train,test,q):
 floor=.03*np.median(I[I>1e-12]);L=np.log(I+floor)
 H=np.c_[np.ones(len(q)),(q-q.mean())/max(q.std(),1e-8)]
 # Unknown per-pattern scale and radial trend fitted only on training spots.
 fit=[np.linalg.lstsq(H[train],y[train]-v[train],rcond=None)[0] for v in L]
 e=np.array([y-v-H@p for v,p in zip(L,fit)])
 tr=np.mean(e[:,train]**2,axis=1);te=np.mean(e[:,test]**2,axis=1)
 return int(np.argmin(tr)),int(np.argmin(te)),te
rows=[]
for i,d in df.groupby('frame'):
 h=d[['h','k','l']].to_numpy();ht=h@g.T.T;q=(np.linalg.norm(h@g.B.T,axis=1)+np.linalg.norm(ht@g.B.T,axis=1))/2
 y=np.log(d.intensity_counts.to_numpy());I=d[['F2_A','F2_B']].to_numpy().T
 orbits=[g.orbit(hh) for hh in h];groups=sorted(set(orbits));rg=np.random.default_rng(23232+i)
 rec=[]
 for rep in range(8):
  part=rg.permutation(len(groups));A={groups[j] for j in part[:len(groups)//2]}
  te=np.array([v in A for v in orbits])
  if te.sum()<4 or (~te).sum()<4:continue
  for train in (te,~te):
   a,b,r=score(i,y,I,train,~train,q)
   rec.append((a,b,r))
 if not rec:continue
 ba=np.array([v[0] for v in rec]);bb=np.array([v[1] for v in rec]);err=np.array([v[2] for v in rec]);pref=fr.loc[fr.frame==i,'PCA_hybrid_stable95'].iloc[0]
 winner=0 if pref=='A' else 1 if pref=='B' else -1
 all_agree='A' if np.all(ba==0)&np.all(bb==0) else 'B' if np.all(ba==1)&np.all(bb==1) else 'unresolved'
 rows.append(dict(frame=i,tests=len(rec),train_test_agreement=float(np.mean(ba==bb)),all_train_test_same=all_agree,hybrid_stable95=pref,hybrid_agrees_fraction=float(np.mean((ba==winner)&(bb==winner))) if winner>=0 else None,heldout_log_RMS_A=float(np.sqrt(err[:,0].mean())),heldout_log_RMS_B=float(np.sqrt(err[:,1].mean()))))
r=pd.DataFrame(rows);r.to_csv(O/'heldout_intensity_check.csv',index=False)
s=json.loads((O/'summary.json').read_text());m=r.hybrid_stable95.isin(['A','B']);ag=m&r.all_train_test_same.eq(r.hybrid_stable95);joined=r.merge(fr[['frame','prior_candidate']],on='frame')
s['heldout_intensity_check']={'frames_evaluable':len(r),'hybrid_preferred_evaluable':int(m.sum()),'hybrid_agree_every_valid_half_split':int(ag.sum()),'hybrid_agree_every_valid_half_split_prior_candidates':int((joined.hybrid_stable95.isin(['A','B'])&joined.all_train_test_same.eq(joined.hybrid_stable95)&joined.prior_candidate.eq(1)).sum()),'all_same_any_model':int(r.all_train_test_same.isin(['A','B']).sum()),'median_train_test_agreement':float(r.train_test_agreement.median()),'note':'8 deterministic orbit-group half splits, both directions; correlated reuses, not independent truth. Screen selected using all data, so validation is conditional, not a blind external confirmation.'}
(O/'summary.json').write_text(json.dumps(s,indent=2))
print(s['heldout_intensity_check'])
print(r[r.frame.isin([164,580])].to_string(index=False))

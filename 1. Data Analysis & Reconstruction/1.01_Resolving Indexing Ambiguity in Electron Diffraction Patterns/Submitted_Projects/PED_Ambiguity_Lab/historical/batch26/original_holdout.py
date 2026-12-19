"""Diagnostic: can recovered intensity measurements predict *previously measured* held-out spots?
Use same simulation basis and thickness grid for comparison, fixed original-orbit splits.
Selection of candidate frames not external truth; not a formal validation.
"""
from pathlib import Path
import sys,numpy as np,pandas as pd,json
sys.path[:0]=['batch24','batch21']
import graph_eval as g
import evaluate as ev
O=Path('batch26');B=pd.read_csv(O/'baseline_intensities.csv');Z=pd.read_csv(O/'reassessment.csv')
rows=[];detail=[]
for _,r in Z[Z.new_preference.eq(1)].iterrows():
 i=int(r.frame);z=np.load(O/'augmented'/f'pattern_{i}.npz');h=z['h'];I=z['intensity'];P=z['pred'];n0=int(r.n_baseline);assert np.array_equal(h[:n0],B[B.frame==i][['h','k','l']].to_numpy())
 original=np.arange(len(h))<n0;q=(np.linalg.norm(h@g.B.T,axis=1)+np.linalg.norm((h@g.T.T)@g.B.T,axis=1))/2;q=(q-q.mean())/max(q.std(),1e-8);H=np.c_[np.ones(len(q)),q]
 orbit=[g.orbit(v) for v in h];groups=sorted(set(orbit[:n0]));newgroup=sorted(set(orbit)-set(groups));rg=np.random.default_rng(26326+i);want=0 if r.verdict_augmented=='A' else 1
 for rep in range(8):
  perm=rg.permutation(len(groups));half={groups[j] for j in perm[:len(groups)//2]};half|={v for v in newgroup if rg.random()<.5}
  te=np.array([v in half for v in orbit])
  for direction,tr in enumerate((te,~te)):
   tr0=tr&original;test=(~tr)&original
   if tr0.sum()<3 or test.sum()<2:continue
   for mode,p in enumerate(P):
    L=ev.log_templates(p);Y=np.log(I)-L
    out=[]
    for train in [tr0,tr]:
     coef=Y[:,:,train]@np.linalg.pinv(H[train]).T;e=Y-coef@H.T
     trss=(e[:,:,train]**2).mean(axis=2);tess=(e[:,:,test]**2).mean(axis=2);at=np.argmin(trss,axis=1);ss=trss[np.arange(2),at];vv=tess[np.arange(2),at]
     out.append((int(np.argmin(ss)),int(np.argmin(vv)),vv))
    detail.append(dict(frame=i,rep=rep,direction=direction,mode=mode,baseline_train=out[0][0],baseline_test=out[0][1],aug_train=out[1][0],aug_test=out[1][1],baseline_error=out[0][2][want],aug_error=out[1][2][want],want=want,new_train=int((tr&~original).sum())))
D=pd.DataFrame(detail);D.to_csv(O/'original_holdout_predictions.csv',index=False)
for i,v in D.groupby('frame'):
 w=int(v.want.iloc[0]);dense=v[v['mode']==5];both=(v.aug_train==w)&(v.aug_test==w)
 rows.append(dict(frame=int(i),directions_dense=len(dense),baseline_dense_log_RMS=float(np.sqrt(dense.baseline_error.mean())),aug_dense_log_RMS=float(np.sqrt(dense.aug_error.mean())),all_modes_original_only_agreement=float(both.mean()),all_modes_original_only_consistent=int(both.all()),directions_using_recovered_dense=int((dense.new_train>0).sum())))
r=pd.DataFrame(rows);r.to_csv(O/'original_holdout_summary.csv',index=False);print(r.to_string(index=False))

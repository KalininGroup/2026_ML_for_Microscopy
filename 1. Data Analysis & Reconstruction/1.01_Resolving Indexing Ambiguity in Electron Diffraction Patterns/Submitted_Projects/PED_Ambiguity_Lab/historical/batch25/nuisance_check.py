"""Post hoc diagnostic of radial nuisance slope sensitivity, not primary criterion."""
from pathlib import Path
import sys,json,numpy as np,pandas as pd
sys.path[:0]=['batch24','batch21']
import graph_eval as g
import evaluate as ev
O=Path('batch25');F=pd.read_csv(O/'frame_results.csv');T=ev.TH
S=F[F.dynamic_robust_preference.isin(['A','B'])]
def test(h,I,pred,i,bound):
 q=(np.linalg.norm(h@g.B.T,axis=1)+np.linalg.norm((h@g.T.T)@g.B.T,axis=1))/2
 q=(q-q.mean())/max(q.std(),1e-8);y=np.log(I);L=ev.log_templates(pred);orbit=[g.orbit(k) for k in h];groups=sorted(set(orbit));rg=np.random.default_rng(23232+i);res=[]
 for rep in range(8):
  part=rg.permutation(len(groups));A={groups[j] for j in part[:len(groups)//2]};te=np.array([v in A for v in orbit])
  if te.sum()<4 or (~te).sum()<4:continue
  for tr in (te,~te):
   e=y-L;xc=q[tr]-q[tr].mean();yc=e[:,:,tr]-e[:,:,tr].mean(axis=-1,keepdims=True)
   beta=np.clip((yc*xc).sum(axis=-1)/max((xc**2).sum(),1e-12),-bound,bound)
   alpha=e[:,:,tr].mean(axis=-1)-beta*q[tr].mean();err=e-alpha[:,:,None]-beta[:,:,None]*q
   train=(err[:,:,tr]**2).mean(axis=2);test=(err[:,:,~tr]**2).mean(axis=2)
   b=np.argmin(train,axis=1);a=train[np.arange(2),b];v=test[np.arange(2),b]
   res.append((int(np.argmin(a)),int(np.argmin(v)),v[0],v[1]))
 return np.array(res)
rows=[]
for _,r in S.iterrows():
 i=int(r.frame);z=np.load(O/f'pattern_{i}.npz');assert z['pred'].shape[0]==10;wanted=0 if r.dynamic_robust_preference=='A' else 1
 row={'frame':i,'prior_candidate':int(r.prior_candidate),'new_vs_step24':int(r.new_vs_step24),'preference':r.dynamic_robust_preference}
 for bound,label in [(2,'bounded_slope'),(0,'scale_only')]:
  tests=[test(z['h'],z['intensity'],v,i,bound) for v in z['pred']]
  row[label+'_all_modes']=int(all((a[:,:2]==wanted).all() for a in tests))
  row[label+'_dense_RMS_A']=float(np.sqrt(tests[5][:,2].mean()))
  row[label+'_dense_RMS_B']=float(np.sqrt(tests[5][:,3].mean()))
 rows.append(row)
df=pd.DataFrame(rows);df.to_csv(O/'nuisance_sensitivity.csv',index=False);ss=json.loads((O/'summary.json').read_text())
ss['nuisance_sensitivity_post_hoc']={}
for label in ['bounded_slope','scale_only']:
 t=df[df[label+'_all_modes']==1];ss['nuisance_sensitivity_post_hoc'][label]={'total':len(t),'original':int(t.prior_candidate.sum()),'new_vs_step24':int(t.new_vs_step24.sum()),'new_vs_step24_original':int((t.new_vs_step24*t.prior_candidate).sum()),'new_frames':t[t.new_vs_step24==1].frame.tolist()}
(O/'summary.json').write_text(json.dumps(ss,indent=2));print(ss['nuisance_sensitivity_post_hoc']);print(df[df.new_vs_step24==1].to_string(index=False))

"""Held-out intensity prediction with model thickness profiled on training orbits."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
sys.path.insert(0,'batch21');import graph_eval as g
O=Path('batch24')
M=json.loads((O/'simulation_metadata.json').read_text())
TH=np.array(M['thickness_nm']); modes=[m[0] for m in M['modes']]
VR=pd.read_csv('batch23/heldout_intensity_check.csv');FR=pd.read_csv('batch23/frame_results.csv')
screen=VR[VR.hybrid_stable95.isin(['A','B'])&VR.hybrid_stable95.eq(VR.all_train_test_same)].merge(FR[['frame','prior_candidate']],on='frame')
def log_templates(pred):
 med=np.median(pred,axis=-1,keepdims=True);return np.log(pred+np.maximum(.03*med,1e-30))
def test(h,I,pred,i):
 q=(np.linalg.norm(h@g.B.T,axis=1)+np.linalg.norm((h@g.T.T)@g.B.T,axis=1))/2
 y=np.log(I);H=np.c_[np.ones(len(q)),(q-q.mean())/max(q.std(),1e-8)];L=log_templates(pred)
 orbit=[g.orbit(k) for k in h];groups=sorted(set(orbit));rg=np.random.default_rng(23232+i)
 results=[]
 for rep in range(8):
  part=rg.permutation(len(groups));A={groups[j] for j in part[:len(groups)//2]};te=np.array([v in A for v in orbit])
  if te.sum()<4 or (~te).sum()<4:continue
  for direction,tr in enumerate((te,~te)):
   err=y-L
   # per branch & thickness, fit two nuisance coefficients using training reflections only.
   a=err[:,:,tr]@np.linalg.pinv(H[tr]).T
   e=err-a@H.T
   train=(e[:,:,tr]**2).mean(axis=2);test=(e[:,:,~tr]**2).mean(axis=2)
   best=np.argmin(train,axis=1);T=train[np.arange(2),best];V=test[np.arange(2),best]
   results.append(dict(rep=rep,direction=direction,train_A=T[0],train_B=T[1],test_A=V[0],test_B=V[1],thick_A=TH[best[0]],thick_B=TH[best[1]],train_winner='A' if T[0]<T[1] else 'B',test_winner='A' if V[0]<V[1] else 'B'))
 return pd.DataFrame(results)
def main():
 rows=[];detail=[];fixed=[]
 for i in screen.frame:
  z=np.load(O/f'pattern_{i}.npz');h=z['h'];I=z['intensity'];P=z['pred'];q=(np.linalg.norm(h@g.B.T,axis=1)+np.linalg.norm((h@g.T.T)@g.B.T,axis=1))/2
  H=np.c_[np.ones(len(q)),(q-q.mean())/max(q.std(),1e-8)]
  ref=screen[screen.frame==i].iloc[0];p=ref.hybrid_stable95
  row=dict(frame=i,prior_candidate=int(ref.prior_candidate),previous=p,n=len(h))
  for j,name in enumerate(modes):
   v=test(h,I,P[j],i)
   if len(v)==0:continue
   vals=(v.train_winner==p)&(v.test_winner==p)
   same='A' if ((v.train_winner=='A')&(v.test_winner=='A')).all() else 'B' if ((v.train_winner=='B')&(v.test_winner=='B')).all() else 'unresolved'
   row.update({name+'_same':same,name+'_tests':len(v),name+'_retains_fraction':float(vals.mean()),name+'_test_RMS_A':float(np.sqrt(v.test_A.mean())),name+'_test_RMS_B':float(np.sqrt(v.test_B.mean())),name+'_median_t_A':float(v.thick_A.median()),name+'_median_t_B':float(v.thick_B.median())})
   v.insert(0,'mode',name);v.insert(0,'frame',i);detail.append(v)
   # Fixed thickness diagnostic using all reflections; no heldout claim.
   err=np.log(I)-log_templates(P[j]);e=err-err@H@np.linalg.pinv(H.T@H)@H.T
   rms=np.sqrt(np.mean(e**2,axis=-1))
   for k,t in enumerate(TH):fixed.append(dict(frame=i,mode=name,thickness_nm=t,RMS_A=rms[0,k],RMS_B=rms[1,k]))
  # convergence check: relative intensities on log scale (scale removed); same thickness
  L=log_templates(P);a=L[0]-L[0].mean(axis=-1,keepdims=True);b=L[1]-L[1].mean(axis=-1,keepdims=True)
  row['coarse_refined_log_rms']=float(np.sqrt(np.mean((a-b)**2)))
  row['all_modes_retain']=int(all(row.get(name+'_same')==p for name in modes))
  row['nominal_retain']=int(row.get('dense_1deg_same',row.get('refined_1deg_same'))==p)
  if 'dense_1deg' in modes:
   a=L[modes.index('expanded_1deg')];b=L[modes.index('dense_1deg')];a=a-a.mean(axis=-1,keepdims=True);b=b-b.mean(axis=-1,keepdims=True);row['expanded_dense_log_rms']=float(np.sqrt(np.mean((a-b)**2)))
  rows.append(row)
 df=pd.DataFrame(rows);df.to_csv(O/'frame_results.csv',index=False);pd.concat(detail).to_csv(O/'heldout_predictions.csv',index=False);pd.DataFrame(fixed).to_csv(O/'fixed_thickness_comparison.csv',index=False)
 summary={'patterns':len(df),'prior_candidates':int(df.prior_candidate.sum()),'modes':{},'all_modes_retain':int(df.all_modes_retain.sum()),'all_modes_retain_prior_candidates':int((df.all_modes_retain*df.prior_candidate).sum()),'all_modes_retain_frames':df[df.all_modes_retain==1].frame.tolist(),'certified':0,'median_coarse_refined_log_rms':float(df.coarse_refined_log_rms.median())}
 if 'expanded_dense_log_rms' in df:summary['median_expanded_dense_log_rms']=float(df.expanded_dense_log_rms.median())
 for name in modes:
  m=df[name+'_same'].eq(df.previous);opp=df[name+'_same'].isin(['A','B'])&~m
  summary['modes'][name]={'retained':int(m.sum()),'prior_candidates_retained':int((m&df.prior_candidate.eq(1)).sum()),'reversed':int(opp.sum()),'unresolved':int((~m&~opp).sum()),'median_heldout_RMS_A':float(df[name+'_test_RMS_A'].median()),'median_heldout_RMS_B':float(df[name+'_test_RMS_B'].median())}
 (O/'summary.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary,indent=2));print(df[df.frame==580].to_string(index=False))
if __name__=='__main__':main()

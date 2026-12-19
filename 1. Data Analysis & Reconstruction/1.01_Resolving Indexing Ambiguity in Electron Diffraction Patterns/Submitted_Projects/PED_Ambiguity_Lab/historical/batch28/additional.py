"""Additional diagnostic validation on all six new initial candidates.
This is a post-screen stress, not an independent experiment.
"""
from evaluate import *
import evaluate as ev
def newparts(a,i):
 rg=np.random.default_rng(749720+i);groups=a['groups'];orb=a['orbits']
 for rep in range(8):
  p=rg.permutation(len(groups));v={groups[j] for j in p[:len(groups)//2]};z=np.array([o in v for o in orb])
  if z.sum()<4 or (~z).sum()<4:continue
  for dr,tr in enumerate((z,~z)):yield rep,dr,tr
if __name__=='__main__':
 f=pd.read_csv(O/'base_frame_results.csv');ids=f[f.scenario_consensus.isin(['A','B'])&~f.frame.isin(PREV)].frame.tolist()
 d.precompute();batch(ids,'nominal')
 ev.partitions=newparts
 rows=[];detail=[]
 for i in ids:
  # Need five existing simulation ensembles plus uncorrected-specimen fit.
  row={'frame':i}
  for m in ['base','dense','wide','low','high','nominal']:
   s=(m,1.,'log','I',True);z=np.load(P/f'{m}_{i}.npz')
   v=ev.check(i,z['pred'],s);lab,delta,a,b,agree=verdict(v)
   if lab in ('A','B'):
    k=0 if lab=='A' else 1;r=z['rms']
    if r[k]>1.5 or r[k]-r[1-k]>.30:lab='unresolved'
   row.update({m+'_extra_verdict':lab,m+'_extra_delta':delta,m+'_extra_agreement':agree})
   v.insert(0,'mode',m);v.insert(0,'frame',i);detail.append(v)
  rows.append(row)
 pd.DataFrame(rows).to_csv(O/'additional_checks.csv',index=False)
 pd.concat(detail).to_csv(O/'additional_holdout.csv',index=False)
 print(pd.DataFrame(rows).to_string(index=False),flush=True)

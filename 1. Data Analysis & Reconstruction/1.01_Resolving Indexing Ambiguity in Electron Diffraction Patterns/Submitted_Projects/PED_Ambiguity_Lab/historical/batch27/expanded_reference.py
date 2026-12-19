"""Secondary exploratory cross-frame reference extension with conditional PCA labels.
Target and all other same-fold frames are omitted from reference construction.
No empirical ground truth; cannot certify a dynamic preference with this extension alone.
"""
import sys,json,time,numpy as np,pandas as pd
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,'batch27');import correlate as c
O=c.O
F=pd.read_csv('batch23/frame_results.csv');pre=F[F.PCA_hybrid_stable95.isin(['A','B'])].set_index('frame').PCA_hybrid_stable95.to_dict()
# Verify A/B labeling convention for all preliminary reference frames through exact original spot IDs.
old=pd.read_csv('batch23/measured_intensities.csv');new=pd.read_csv(O/'observed_intensities.csv')
join=old[['frame','spot_id','h','k','l']].merge(new[['frame','spot_id','h','k','l']],on=['frame','spot_id'],suffixes=('_old','_new'))
join['same']=(join.h_old==join.h_new)&(join.k_old==join.k_new)&(join.l_old==join.l_new)
check=join.groupby('frame').same.agg(['size','mean'])
labels={int(i):v for i,v in pre.items() if i in check.index and check.loc[i,'size']>=6 and check.loc[i,'mean']==1}
labels.update(c.ANC);ids=sorted(labels)
rng=np.random.default_rng(27099);order=rng.permutation(np.arange(1,665));fold={int(i):k%5 for k,i in enumerate(order)}
def main():
 t=time.time();rows=[];null=[];catalogues=[]
 for k in range(5):
  train=[i for i in ids if fold[i]!=k];target=[i for i in range(1,665) if fold[i]==k and i not in c.PILOT]
  cat=c.catalogue(train,labels=labels);alt=[c.catalogue(train,m,labels) for m in c.MODES[1:]]
  dr=[c.catalogue([i for j,i in enumerate(train) if j%5!=d],labels=labels) for d in range(5)]
  catalogues.append(dict(fold=k,train=len(train),catalogue=len(cat),hkl_support2=sum(v['n']>=2 for v in cat.values()),hkl_support3=sum(v['n']>=3 for v in cat.values())))
  elig=[]
  for i in target:
   z=c.evaluate_frame(i,cat);z3=c.evaluate_frame(i,cat,minsup=3)
   row=dict(frame=i,fold=k,reference_label=labels.get(i,''),anchor_label=c.ANC.get(i,''),status='anchor' if i in c.ANC else 'prior_unresolved' if i in c.TARGETS else 'other',**z,support3_verdict=z3['verdict'],strict=0)
   if z['tests']>=8:elig.append(i)
   if z['verdict'] in ('A','B'):
    v=z['verdict'];ar=[c.evaluate_frame(i,d,m)['verdict'] for d,m in zip(alt,c.MODES[1:])]
    ar.append(c.evaluate_frame(i,cat,radial=False)['verdict']);de=[c.evaluate_frame(i,d)['verdict'] for d in dr]
    row.update(large_verdict=ar[0],model_verdict=ar[1],scale_only_verdict=ar[2],delete_agrees=sum(x==v for x in de),delete_opp=sum(x in ('A','B') and x!=v for x in de),strict=int(all(x==v for x in ar) and sum(x==v for x in de)>=3 and not any(x in ('A','B') and x!=v for x in de)))
   rows.append(row)
  # Radial-shell scramble control for observed reference intensity values (not absence).
  bins=defaultdict(list)
  for h in cat:bins[int(c.radius(h)/.12)].append(h)
  for n in range(25):
   ncat={h:dict(v) for h,v in cat.items()}
   for hs in bins.values():
    vv=rng.permutation([cat[h]['mu'] for h in hs])
    for h,v in zip(hs,vv):ncat[h]['mu']=float(v)
   vv=[c.evaluate_frame(i,ncat)['verdict'] for i in elig]
   null.append(dict(fold=k,rep=n,prefs=sum(v in ('A','B') for v in vv),prior_unresolved=sum(v in ('A','B') and i in c.TARGETS for i,v in zip(elig,vv))))
  print('fold',k,'ref',len(train),'eligible',len(elig),'seconds',round(time.time()-t,1),flush=True)
 df=pd.DataFrame(rows);df.to_csv(O/'expanded_frame_results.csv',index=False);pd.DataFrame(catalogues).to_csv(O/'expanded_catalogue_folds.csv',index=False);pd.DataFrame(null).to_csv(O/'expanded_null.csv',index=False)
 s=df[df.status=='prior_unresolved'];a=df[df.status=='anchor'];p=s[s.verdict.isin(['A','B'])];strict=s[s.strict.eq(1)]
 n=pd.DataFrame(null).groupby('rep').prior_unresolved.sum()
 out=dict(reference_conditional_labels=len(labels),strict_anchor_labels=len(c.ANC),reference_additional_preliminary=len(labels)-len(c.ANC),prior_unresolved_evaluable=int(s.tests.ge(8).sum()),prior_unresolved_preferences=len(p),prior_unresolved_strict=len(strict),prior_unresolved_primary_frames=p.frame.tolist(),prior_unresolved_strict_frames=strict.frame.tolist(),prior_unresolved_support3_agree=int((p.support3_verdict==p.verdict).sum()),anchor_evaluable=int(a.tests.ge(8).sum()),anchor_pref=int(a.verdict.isin(['A','B']).sum()),anchor_agreements=int((a.verdict==a.anchor_label).sum()),anchor_conflicts=int((a.verdict.isin(['A','B'])&a.verdict.ne(a.anchor_label)).sum()),null_mean_prior_unresolved=float(n.mean()),null_max_prior_unresolved=int(n.max()),new_certified=0,warning='Preliminary PCA labels are uncertain and reference reuse is not independent truth. Fivefold separation excludes every tested frame. Same observed common support; no imputation or absent reflections. Expanded-only preferences exploratory.')
 (O/'expanded_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2));print(p[['frame','reference_label','verdict','strict','informative','groups','tests','agree','RMS_A','RMS_B','support3_verdict']].to_string(index=False))
if __name__=='__main__':main()

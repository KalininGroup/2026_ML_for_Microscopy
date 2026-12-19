"""Label every dumped candidate with the official metric, then evaluate candidate-selection rules.
usage: forward_select.py DUMPDIR TRUTH.jsonl OUT.parquet   (labels; cached)
Rules are tuned on validation only; the frozen rule is applied to test once."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).parent))
from official_score import target,pred
from pymatgen.analysis.structure_matcher import StructureMatcher
import warnings;warnings.filterwarnings('ignore')
M=StructureMatcher(stol=0.5,angle_tol=10,ltol=0.3)
def label(dump,truth,out):
 out=Path(out)
 if out.exists():return pd.read_parquet(out)
 T={s['hf_id']:s for s in map(json.loads,open(truth))};rows=[]
 for f in sorted(Path(dump).glob('*.json')):
  d=json.load(open(f));tg=target(T[d['id']])
  for c in d['candidates']:
   try:r=M.get_rms_dist(pred(c),tg);r=None if r is None else float(r[0])
   except Exception:r=None
   rows.append(dict(id=d['id'],**{k:c[k] for k in ['candidate_id','B3_rank','B3_score','R5','fit_rmse','image_term','scatter_term','k','fwd_nrmse','fwd_pearson']},n_atoms=len(c['elements']),rms=r))
 df=pd.DataFrame(rows);df.to_parquet(out);return df
def summarize(df,pick,name,n_total):
 s=df.loc[pick];m=s.rms.notna()
 return dict(rule=name,matched=int(m.sum()),official=round(s.rms[m].mean(),4),under01=int((s.rms<.1).sum()),changed=int((s.B3_rank!=1).sum()),N=n_total)
def rules(df,K=10):
 df=df[df.B3_rank<=K];g=df.groupby('id');n=g.ngroups;res=[]
 res.append(summarize(df,g.B3_rank.idxmin(),'B3+H3 rank 1 (current)',n))
 res.append(summarize(df,g.fwd_nrmse.idxmin(),f'min forward nrmse in top {K}',n))
 # relative forward evidence: switch away from rank 1 only if a candidate is better by margin
 for marg in [.005,.01,.02,.04]:
  pick=[]
  for i,x in g:
   r1=x.loc[x.B3_rank.idxmin()];b=x.loc[x.fwd_nrmse.idxmin()]
   pick.append(b.name if b.fwd_nrmse<r1.fwd_nrmse-marg else r1.name)
  res.append(summarize(df,pick,f'switch if forward better by >{marg}',n))
 for lam in [1,3,10,30]:
  sc=df.B3_rank.rank()*0+df.groupby('id').B3_rank.rank()+lam*(df.fwd_nrmse-df.groupby('id').fwd_nrmse.transform('min'))*10
  res.append(summarize(df,sc.groupby(df.id).idxmin(),f'B3 rank + {lam}x forward gap',n))
 o=df.assign(o=df.rms.fillna(9)).groupby('id').o.idxmin();res.append(summarize(df,o,f'oracle best of top {K} (uses truth)',n))
 return pd.DataFrame(res)
if __name__=='__main__':
 df=label(*sys.argv[1:4])
 for K in [3,5,10]:print(f'--- top {K}');print(rules(df,K).to_string(index=False))

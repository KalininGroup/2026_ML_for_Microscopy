from pathlib import Path
import pandas as pd,numpy as np,gzip,json
from collections import Counter
d=Path('10_ML2_candidate_pool/val');o=Path('11_height_candidate_evaluation')
a=pd.read_parquet(d/'cartesian_labels.parquet');q=pd.read_csv(o/'oof_regression_scores.csv')
w=pd.concat([a,q],ignore_index=True);p=w.groupby('sample_id')
print('extra',p.hit.max().sum(),p.matched.max().sum())
pd.DataFrame([[t,int((w.rms.lt(t)&w.comparable.eq(1)).groupby(w.sample_id).max().sum())] for t in [.025,.05,.075,.10,.15,.20,.30]],columns=['threshold','combined_oracle']).to_csv(o/'with_oof_control.csv',index=False)
for n in [200,400]:
 f=Path('15_integrated_prediction')/str(n);p=json.load(open(f/'predictions.json'))
 assert len({t['sample_id'] for t in p})==473
 for t in p:
  c=np.array(t['frac']);L=np.array(t['lattice']);assert np.isfinite(c).all() and len(c)==len(t['elements']) and (c>=0).all() and (c<1).all() and abs(np.linalg.det(L))>.01
 print(n,'valid',len(p),'negative handedness',sum(np.linalg.det(t['lattice'])<0 for t in p))

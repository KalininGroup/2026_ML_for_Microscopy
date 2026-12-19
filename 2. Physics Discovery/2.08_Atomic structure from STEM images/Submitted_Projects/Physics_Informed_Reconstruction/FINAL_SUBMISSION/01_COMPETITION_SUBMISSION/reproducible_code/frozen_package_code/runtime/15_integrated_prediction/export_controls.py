from export_frame import standard
from pathlib import Path
import numpy as np,json,gzip
out={'B3':[],'BH3':[]}
for t in map(json.loads,gzip.open('10_ML2_candidate_pool/val/pool.jsonl.gz')):
 k=t['uid'].split('_')[-1]
 if k not in out:continue
 c=t['c'];L,frac=standard(np.array(t['L']),np.c_[np.array(t['xy'])%1,(.5+np.array(t['z'])/c)%1])
 out[k].append(dict(sample_id=t['sample_id'],uid=t['uid'],lattice=[[float(x),float(y),0] for x,y in L]+[[0,0,c]],elements=t['elements'],frac=frac.tolist()))
for k,a in out.items():
 assert len(a)==473
 Path('15_integrated_prediction',k+'_predictions.json').write_text(json.dumps(a))

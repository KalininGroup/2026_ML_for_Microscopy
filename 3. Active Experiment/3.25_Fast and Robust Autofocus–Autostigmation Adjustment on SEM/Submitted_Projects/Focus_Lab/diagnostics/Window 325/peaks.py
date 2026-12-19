"""Descriptive rank check on existing recorded frames. No model is selected here."""
from pathlib import Path
import numpy as np,os,csv
p=Path(__file__).resolve().parent
repo=Path(os.environ['TRAVEL_ROOT'])
rows=[]
for f in sorted((repo/'control-study/features').glob('vol_*.npz')):
    with np.load(f,allow_pickle=False) as data:
        xyz=data['xyz'].astype(int);x=data['x']
    i,=np.flatnonzero((xyz==0).all(axis=1))
    multi=np.logaddexp(x[:,0::4],x[:,1::4])
    for name,val in [('full',multi[:,0]),('half',multi[:,1]),('four_scale',multi.mean(axis=1))]:
        j=np.argsort(-val)[0]
        rows.append(dict(v=f.stem,score=name,n=len(x),expert=float(val[i]),rank=1+int(np.sum(val>val[i])),ties=int(np.sum(val==val[i]))-1,
                        gap=float(val[i]-np.delete(val,i).max()),maximum=xyz[j].tolist()))
assert len(rows)==120
for n in ('full','half','four_scale'):
    part=[x for x in rows if x['score']==n]
    print(n,sum(x['gap']>0 for x in part),min(x['gap']for x in part))
with (p/'results/peaks.csv').open('w',newline='',encoding='utf8')as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

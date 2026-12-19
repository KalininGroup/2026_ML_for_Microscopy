"""Secondary cross-comparison. Selected after inspecting the original sweep.
The unit-step hybrid and selected search can differ in schedule and learned moves.
The matched causal contrast in Protocol.md is unchanged.
"""
from pathlib import Path
import numpy as np,csv,os
p=Path(os.environ.get("SEM_WORK",Path(__file__).resolve().parent/"results"))
units=[]
for file in sorted((p/"episodes").glob("*.npz")):
 with np.load(file)as z:
    names=z["arms"].tolist();codes=z["reasons"].tolist()
    a=z["results"][z["budgets"].tolist().index(25)]
    def hit(mode):
        x=a[names.index(mode)]
        return np.all(x[:,:3]==0,axis=1)&~np.isin(x[:,5],[codes.index(s)for s in ('truncated','exit')])
    s,h,u,f=map(hit,('search','hybrid','multiH','multi'))
    units.append(dict(date=str(z["date"]),volume=file.stem,n=len(s),search=100*s.mean(),hybrid=100*h.mean(),unit_hybrid=100*u.mean(),unit_search=100*f.mean(),gain=100*(u.mean()-s.mean()),wins=int(sum(u&~s)),losses=int(sum(~u&s))))
assert len(units)==40
rows=[]
for date in sorted(set(a['date'] for a in units))+['all']:
 r=[a for a in units if a['date']==date or date=='all']
 out={'date':date,'volumes':len(r)}
 for k in ('n','wins','losses','search','hybrid','unit_hybrid','unit_search','gain'):
    out[k]=(sum if k in ('n','wins','losses') else np.mean)([a[k]for a in r])
 rows.append(out)
 print(date,round(out['gain'],3),out['wins'],out['losses'])
with (p/'posthoc.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

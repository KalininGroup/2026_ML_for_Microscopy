"""Descriptive only. Does local coverage differ between hits and misses?"""
from pathlib import Path
import numpy as np,json
from scipy.spatial import cKDTree
root=Path(__file__).resolve().parent
points=json.loads((root/'problems/wse/hidden/points.json').read_text())
rows=[]
for k,v in points.items():
    i,s=map(int,k.split('_'))
    observed=(np.random.default_rng([20261216,s,i]).permutation(1024**2)<262144).reshape(1024,1024)
    t=np.array(v['truth'])
    y,x=t.astype(int).T[::-1]
    near=np.pad(observed,2)
    counts=sum(near[y+dy,x+dx].astype(int) for dy in range(5) for dx in range(5))
    valid=(x>=2)&(x<1022)&(y>=2)&(y<1022)
    hits=[cKDTree(v[m]).query(t)[0]<=4 for m in ['aware','recon']]
    rows.extend(zip(counts[valid],hits[0][valid],hits[1][valid]))
a=np.array(rows)
report=[]
for lo,hi in [(0,3),(4,6),(7,25)]:
    group=a[(a[:,0]>=lo)&(a[:,0]<=hi)]
    report.append(dict(observed_in_5x5=[lo,hi],targets=len(group),aware_recall=float(group[:,1].mean()),recon_recall=float(group[:,2].mean())))
print(report)
(root/'coverage.json').write_text(json.dumps(report,indent=2))

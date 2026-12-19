"""Independent decode of stored Hitachi results using only CSV and grid sizes."""
import csv,gzip
from pathlib import Path
import numpy as np,pandas as pd,os
D=Path(__file__).parent
P=Path(os.environ['PACK325'])
sizes={r.volume_id:r.grid_size//2 for r in pd.read_csv(P/'data/volumes.csv').itertuples()}
summary=pd.read_csv(D/'reused_summary.csv')
for v,h in sizes.items():
    with gzip.open(D/'reused'/(v+'.csv.gz'),'rt')as f:rows=list(csv.DictReader(f))
    assert len(rows)==(2*h+1)**3*18
    start=np.array([[int(r['start_'+j])for j in 'zxy']for r in rows],dtype=int)
    raw=[bytes.fromhex(r['path'])for r in rows]
    ln=np.array([len(r)for r in raw])
    assert ln.max()<=24
    moves=np.frombuffer(b''.join(q.ljust(24,b'\x3e')for q in raw),np.uint8).reshape((-1,24))
    step=np.stack((moves//25,moves//5%5,moves%5),axis=-1).astype(int)-2
    assert (np.count_nonzero(step,axis=2).sum(1)==ln).all()
    points=start[:,None,:]+step.cumsum(1)
    rad=abs(points).max(2)
    active=np.arange(24)<ln[:,None]
    reach=(rad==0).any(1)|(abs(start).sum(1)==0)
    extended=((rad>h)&(rad<=h+2)&active).sum(1)
    d=pd.DataFrame(rows)
    for k,j in [('success',rad[:,-1]==0),('visits',reach),('used_extension',extended),('exit',rad.max(1)>h+2)]:
        assert np.array_equal(d[k].astype(int).to_numpy(),j),(v,k)
    d['exact']=d.success.astype(int);d['strict']=d.exact*(extended==0);d['exit']=d.exit.astype(int);d['travel']=np.abs(step).sum((1,2))
    d['requests']=ln+1;d['seed']=d.seed.astype(int);d['seen']=reach
    cols=['exact','strict','exit','travel','requests','seen']
    s=d.groupby(['seed','arm'])[cols].mean()
    z=summary[summary.volume==v].set_index(['seed','arm']).loc[s.index,cols]
    np.testing.assert_allclose(s.values,z.values,atol=1e-10)
g=summary.groupby('arm')[cols].mean()
assert abs(g.loc['agreement','exact']-.842406275128415)<1e-8
assert abs(g.loc['plain','exact']-.7753070477596192)<1e-8
print('Verified',summary.n.sum(),'paths')
print(g.round(5).to_string())
print(summary.groupby(['date','arm']).exact.mean().unstack().round(4).to_string())


"""Family-weighted empirical negative quantiles, measured on prior draws."""
from pathlib import Path
import numpy as np
import argparse,hashlib,json,math,datetime
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def blend(s,z):
    x=z.mean(2)
    a=np.exp(x-x.max(2,keepdims=True))
    p=(a/a.sum(2,keepdims=True))[:,:,1]
    return p,p[:,:,None]*s[:,:,2]+(1-p[:,:,None])*s[:,:,3]
def q96(x,g):
    _,idx,cnt=np.unique(g,return_inverse=True,return_counts=True)
    total=math.lcm(*map(int,cnt))
    weight=total//cnt[idx]
    order=np.argsort(x)
    boundary=24*weight.sum()
    k=np.argmax(25*np.cumsum(weight[order])>=boundary)
    return float(x[order[k]])
def fit(root):
    d=json.loads((root/'design.json').read_text())
    assert d['seed']==912800
    f=root/'scores.npz'
    with np.load(f,allow_pickle=False)as v:
        z=v['render']==0
        coord=np.array(d['labels'])[v['origin'][z]]
        g=coord[:,1]*100+coord[:,2]
        _,s=blend(v['score'][z],v['logit'][z])
    assert len(np.unique(g))==12
    grid=np.array([[q96(s[:,j,k],g)for k in (0,2,4,6)]for j in range(3)])
    return dict(plan=sha(Path(__file__).with_name('NOISY.md')),calibration=sha(f),source=d['lock'],
                grid=grid.tolist(),hf2=float(grid[1].max()),rest=float(grid[[0,2]].max()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    t=fit(a.source)
    if a.verify:
        check=json.loads(a.output.read_text());check.pop('utc')
        assert check==t
    else:
        a.output.parent.mkdir(exist_ok=True,parents=True)
        assert not a.output.exists()
        t['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        a.output.write_text(json.dumps(t,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(t['hf2'],t['rest'])

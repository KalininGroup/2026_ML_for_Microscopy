"""Paired focus probes. Training uses only records in the explicitly permitted volumes."""
import sys,os,csv,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import numpy as np
from optics import base,ds,source
from sklearn.ensemble import ExtraTreesRegressor

def pair(lo,hi):
    # Signed changes in log energy remove a multiplicative gain common to the pair.
    diff=hi-lo
    shape=(hi+lo)/2.
    return np.concatenate([diff,shape-shape.mean(-1,keepdims=True)],axis=-1)

def samples(v):
    with np.load(base/'features'/(v+'.npz'),allow_pickle=False) as pack:
        coords=pack['xyz']; x=pack['x']
    lookup={tuple(c):i for i,c in enumerate(coords)}
    ids=[];labels=[]
    for z,a,b in coords:
        if (z-1,a,b) in lookup and (z+1,a,b) in lookup:
            ids.append([lookup[z-1,a,b],lookup[z+1,a,b]])
            labels.append([z,a,b])
    left,right=np.asarray(ids).T
    return pair(x[left],x[right]),np.array(labels,dtype=float)

def train(allowed):
    xy=[samples(v) for v in allowed]
    x,y=[np.concatenate(t) for t in zip(*xy)]
    weights=np.concatenate([np.full(len(a),1./len(a)) for a,_ in xy])
    reg=ExtraTreesRegressor(n_estimators=64,random_state=325,max_features=.65,min_samples_leaf=6,n_jobs=2)
    reg.fit(x,y,sample_weight=weights)
    return reg

def partitions():
    folds=json.loads((source/'configs/folds_cv5.json').read_bytes())['folds']
    with (ds/'volumes.csv').open(encoding='utf-8-sig',newline='') as f:
        dates={r['volume_id']:r['acquired_date'] for r in csv.DictReader(f)}
    out={}
    for rec in folds:
        out['fold'+str(rec['fold'])]=(sorted(rec['train']),sorted(rec['val']))
    for day in sorted(set(dates.values())):
        out['day'+day]=(sorted(v for v,d in dates.items() if d!=day),sorted(v for v,d in dates.items() if d==day))
    for k,(a,b) in out.items():
        assert not set(a)&set(b) and sorted(a+b)==sorted(dates)
        if k.startswith('day'):assert not {dates[v] for v in a}&{dates[v] for v in b}
    return out

class Fast:
    # Batch over the learned trees for one image pair at a time.
    def __init__(self,reg):
        t=[r.tree_ for r in reg.estimators_]
        self.start=np.cumsum([0]+[r.node_count for r in t[:-1]])
        self.left=np.concatenate([r.children_left+k for r,k in zip(t,self.start)])
        self.right=np.concatenate([r.children_right+k for r,k in zip(t,self.start)])
        self.f=np.concatenate([r.feature for r in t])
        self.th=np.concatenate([r.threshold for r in t])
        self.v=np.concatenate([r.value[:,:,0] for r in t])
        self.depth=max(r.max_depth for r in t)
    def __call__(self,z):
        z=z.astype('float32')
        j=self.start
        for _ in range(self.depth):
            f=self.f[j]
            j=np.where(f<0,j,np.where(z[f]<=self.th[j],self.left[j],self.right[j]))
        assert (self.f[j]<0).all()
        return self.v[j].mean(0)

def fit(allowed):
    model=train(allowed)
    fast=Fast(model)
    x=samples(allowed[0])[0][:40]
    assert np.allclose([fast(a) for a in x],model.predict(x),rtol=0,atol=1.e-10)
    return fast

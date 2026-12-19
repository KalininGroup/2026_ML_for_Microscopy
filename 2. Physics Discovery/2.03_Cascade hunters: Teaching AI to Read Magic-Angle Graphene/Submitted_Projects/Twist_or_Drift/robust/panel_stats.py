"""Reduce saved CNN outputs, verify the pairing and compare with fixed physical fits."""
from pathlib import Path
import numpy as np
from scipy.special import softmax
import json,argparse,hashlib,math

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def stats(x,P):
    assert x.shape==(len(P),4,3)
    v=x-P[:,None,:]
    return dict(n=len(x)*4,mae=abs(v).mean((0,1)).tolist(),bias=float(v[:,:,0].mean()),
           above03=int((abs(v[:,:,0])>.0300000001).sum()))

def assess(path,bias):
    d=read(path/'design.json')
    assert all(sha(path/k)==h for k,h in read(path/'forecasts.json')['files'].items())
    assert d['weights']==sha(path/'locked.json') and len(read(path/'locked.json')['models'])==32
    assert d['bias']==sha(bias/'locked.json')
    names=d['methods'];assert names==['plain','randomized']
    labs=np.array(d['parameters'])
    assert labs.shape==(86,3)
    rows=d['examples']
    cubes=[t for t in rows if t[0]=='cube']
    n=len(cubes)
    assert n+490==len(rows)
    sims={}
    for key,lo,m in (('calibrate',n,320),('check',n+320,170)):
        x=[]
        for j in range(4):
            q=read(bias/key/f'panel{j}.json')
            assert [[key,t['rep'],0,t['arm'],t['params']]for t in q]==rows[lo:lo+m]
            x.append([s['mean']for s in q])
        sims[key]=(lo,lo+m,np.stack(x,axis=1))
    shots=[]
    for j in range(4):
        with np.load(path/f'logits{j}.npz',allow_pickle=False) as data:
            t=data['scores'].astype(float)
        assert t.shape==(2,4,len(rows)+1,86) and np.isfinite(t).all()
        shots.append(t)
    raw=np.stack(shots,axis=3)
    v=softmax(raw,axis=-1)@labs
    z=v.mean(1)
    probe=0
    for i in [0,n-1,n,n+319,n+320,len(rows)-1,len(rows)]:
        for j in range(4):
            for m in range(2):
                out=[]
                for l in raw[m,:,i,j]:
                    a=max(l);w=[math.exp(e-a)for e in l]
                    out.append([math.fsum(q*p for q,p in zip(w,c))/math.fsum(w)for c in labs.T])
                assert np.max(abs(np.mean(out,0)-z[m,i,j]))<1e-12
                probe+=1
    assert [row[3]for row in cubes]==['LMF','HF2']*(n//2)
    assert [row[:3]for row in cubes[::2]]==[row[:3]for row in cubes[1::2]]
    ids=sorted(set(r[1]for r in cubes))
    assert [(r[1],r[2])for r in cubes[::2]]==[(i,s)for i in ids for s in range(4)]
    P=np.asarray([r[4]for r in cubes[::2]])
    assert np.array_equal(P,np.asarray([r[4]for r in cubes[1::2]]))
    assert len(np.unique(P,axis=0))==len(ids)
    assert all(not np.isin(P[:,k],labs[:,k]).any()for k in range(3))
    F,inv=np.unique(P[:,1:],return_inverse=True,axis=0)
    inv=inv.ravel();idx=np.random.default_rng(912643).integers(len(F),size=(20000,len(F)))
    counts=np.bincount(inv)
    out=dict(checked=probe,n_materials=len(ids),families=len(F),n_maps=n*4,
             constant={str(c):float(abs(P[:,0]-c).mean())for c in (1.04,1.05)},cube={},other={})
    for k,key in enumerate(('LMF','HF2')):
        pred=z[:,k:n:2]
        s={name:stats(g,P)for g,name in zip(pred,names)}
        err=abs(pred[:,:,:,0]-P[None,:,None,0]).mean(-1)
        delta=err[0]-err[1]
        vect=np.bincount(inv,weights=delta)[idx].sum(-1)/counts[idx].sum(-1)
        s.update(gain=float(delta.mean()),limits=np.percentile(vect,[2.5,97.5]).tolist(),
                 by_family=(np.bincount(inv,weights=delta)/counts).tolist())
        out['cube'][key]=s
    a,b=out['cube']['LMF'],out['cube']['HF2']
    out['generalizes']=bool(a['gain']>=-.003 and b['limits'][0]>0 and b['randomized']['mae'][0]<out['constant']['1.05'])
    for k,(lo,hi,x) in sims.items():
        P=np.asarray([r[4]for r in rows[lo:hi]])
        q=np.array([r[3]for r in rows[lo:hi]])
        arm={**dict(zip(names,z[:,lo:hi])),'physical':x}
        out['other'][k]={str(dom):{m:stats(v[q==dom],P[q==dom])for m,v in arm.items()}for dom in np.unique(q)}
    b=read(bias/'comparison.json')
    assert b['labels'][:4]==[1.06,1.06,1.13,1.13]
    fixed=b['results']['original']
    out['experiments']={}
    for i,m in enumerate(names):
        x=z[i,-1];e=abs(x[:,0]-np.asarray(b['labels'][:4]));by=e.reshape(2,2).mean(1)
        span=abs(x[[0,2],0]-x[[1,3],0])
        checks=dict(constant=e.mean()<.045,sealed=e.mean()<fixed['mae'],
                   devices=bool(np.all(by<=np.asarray(fixed['by_device'])+1e-12)),span=span.mean()<=fixed['avg_span']+1e-12)
        out['experiments'][m]=dict(mean=x.tolist(),sd=v[i,:,-1].std(axis=0,ddof=1).tolist(),
            error=e.tolist(),mae=float(e.mean()),by_device=by.tolist(),span=span.tolist(),avg_span=float(span.mean()),
            checks={k:bool(t)for k,t in checks.items()},passes=all(checks.values()))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path);p.add_argument('bias',type=Path);p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    data=assess(a.path,a.bias);dest=a.path/'summary.json'
    if a.verify or dest.exists():
        def compare(p,q):
            if isinstance(p,dict):
                assert set(p)==set(q)
                for k,v in p.items():compare(v,q[k])
            elif isinstance(p,(float,list)):np.testing.assert_allclose(p,q,rtol=0,atol=2e-12)
            else:assert p==q
        compare(data,read(dest))
    else:dest.write_text(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print(data['n_maps'],data['generalizes'],data['experiments']['randomized'])

"""Competing full-grid physical hypotheses and template-free registration."""
import argparse,time,sys,json
from pathlib import Path
import numpy as np
from materials import (FIELDS,GATE_IDS,CLASSES,axes,adjacency,load_blocks,Library,sha,dump)
from profile_gate import profile,search
import registered
from registered import Geometry,coords,convolution

class Broad(Geometry):
    """Use a symmetric interior with interpolation support for every trial."""
    def __init__(self,field,**opts):
        super().__init__('bias33',**opts)
        if field=='bias33':return
        assert field=='both33'
        self.field=field
        X,g=axes('wide');Y,h=axes(field)
        self.ch=np.flatnonzero(abs(h)<=24.)
        V=Y[self.cy];Z=h[self.ch];z=Z-Z.mean()
        self.E=np.arange(-8.5,8.51,.5)
        self.J,self.L=coords(X,V[None,:]+self.E[:,None])
        self.G0,self.GV=coords(g,Z.mean()+self.gates[:,0:1]+self.gates[:,1:2]*z[None,:])
        self.E0,self.EV=coords(self.E,self.energy[None,:,0]+self.energy[None,:,1]*z[:,None])
        self.sizes=(len(z),len(g),len(self.E),len(self.gates),len(self.energy))
        self.config.update(field=field,n_target_gates=len(Z))

def reg(S,T,parent,field,devices):
    # Limit the override to this serial call. All other fields retain the old mapping.
    saved=registered.Geometry
    try:
        registered.Geometry=Broad
        return registered.run(S,T,parent,field,devices=devices,batch=10,log=True,degree=2)
    finally:
        registered.Geometry=saved

def edgecost(labels,src,tgt):
    E=adjacency(np.rint(labels*np.array([100,10,100])).astype(int))
    A=np.log(np.maximum(src.astype(float),1.e-10))
    B=np.log(np.maximum(tgt.astype(float),1.e-10))
    cols=[]
    for c in range(len(CLASSES)):
        i,j=np.where(E[:,c,:])
        assert len(i)>0
        cols.append((A[:,i]+B[:,j]).min(axis=1))
    return np.stack(cols,axis=1)

def measure(lib,kind,X,devices,verify=False):
    dt=time.perf_counter()
    # Read reduction blocks immediately to avoid accumulating full gate profiles.
    L=[]
    for start in range(0,len(X),192):
        targets=X[start:start+192]
        values,info=profile(lib,search(kind),targets,devices=devices,chunk=12,limit=1050)
        if verify and start==0:
            refs,_=profile(lib,search(kind),targets[:1],devices=None,items=[0,24,85])
            delta=float(np.max(abs(refs-values[:1,[0,24,85]])))
            print('profile CPU max',kind,delta)
            assert delta<2.e-6
        L.append(values.min(2).astype(float))
        del values
        print(kind,start+len(targets),round(time.perf_counter()-dt,2),flush=True)
    return np.concatenate(L)

def run(a):
    devs=list(map(int,a.devices.split(',')))
    folder=a.out/a.stage
    folder.mkdir(exist_ok=True,parents=True)
    meta,Y=load_blocks(a.root,a.stage,('survey','target'))
    X=Y['survey']
    if a.check:X=X[:2]
    # The same survey recurs for four drift levels. Calculate its score only once.
    assert len(X)%8==0 or a.check
    if not a.check:
        assert np.array_equal(X,X[::4].repeat(4,axis=0))
        X=X[::4]
    lib=Library();P=lib.labels()
    assert len(P)==86
    opts=dict(source_sha=sha(a.root/a.stage/'complete.json'),candidates=P.tolist(),classes=CLASSES,
              checked_subset=bool(a.check))
    S=folder/'survey.npy'
    if S.exists():
        A=np.load(S,allow_pickle=False)
        assert len(A)==len(X) and not a.check
    else:
        A=measure(lib,'wide',X,devs,a.check)
        if not a.check:np.save(S,A,allow_pickle=False)
    y=Y['target'][:2] if a.check else Y['target']
    ix=np.repeat(np.arange(len(X)),4 if a.check else 16)
    for k,field in enumerate(FIELDS):
        f=folder/(field+'.npz')
        if not a.check and f.exists():
            assert json.loads(f.with_suffix('.json').read_text())['hash']==sha(f)
            continue
        T=np.take(y,GATE_IDS[k],axis=-1).reshape(-1,81,33)
        t0=time.perf_counter()
        Z,info=reg(X,T,ix,field,devs)
        print('aligned',field,len(T),info['seconds'])
        result=dict(opts,geometry=info['design'])
        if a.check:
            G=Broad(field,compact=True,degree=2,log=True)
            small=G.reference(X[:1],T[:1])
            import cupy as cp
            diffs=[]
            for d in devs:
                with cp.cuda.Device(d):
                    loss=cp.asnumpy(G.cuda(X[:1],T[:1]))
                diffs.append(float(abs(small-loss).max()))
                assert diffs[-1]<3.e-6
            print('residual CPU max',field,diffs)
            result.update(parity=diffs,rows_per_comparison=small.size)
            if k==0:
                baseline=Geometry(field,degree=2,log=True)
                b=cp.asnumpy(baseline.cuda(X[:1],T[:1]))
                e=cp.asnumpy(Broad(field,degree=2,log=True).cuda(X[:1],T[:1]))
                assert np.array_equal(b,e)
        B=measure(lib,field,T,devs,a.check)
        C=edgecost(P,A[ix],B)
        assert C.shape==(len(T),4) and np.isfinite(C).all()
        result.update(n=len(T),surveys=len(X))
        if a.check:
            dump(folder/('check_'+field+'.json'),result)
        else:
            with f.with_suffix('.tmp').open('wb') as o:
                np.savez(o,survey=A,target=B,row=ix,cost=C,**Z)
            f.with_suffix('.tmp').replace(f)
            result['hash']=sha(f)
            dump(f.with_suffix('.json'),result)
        print('finished',field,time.perf_counter()-t0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--stage',choices=('dev','test'),required=True)
    p.add_argument('--check',action='store_true')
    p.add_argument('--devices',default='0,1,2,3')
    run(p.parse_args())

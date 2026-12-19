"""Enumerate the eight admissible intervention masks among all original candidates."""
from combinations import BITS,labels,load_data
from physical import profile,search,Library,sha,dump
from pathlib import Path
import numpy as np
import argparse,time,json

def cost(A,B,links,idx):
    # Minimum directed joint cost conditional on the three intervention indicators.
    A=np.log(np.maximum(A,1.e-10))
    B=np.log(np.maximum(B,1.e-10))
    values=np.full((len(B),8),np.inf)
    for k,g in enumerate(links):
        i,j=np.where(g)
        assert len(i)>0
        values[:,k]=(A[idx][:,i]+B[:,j]).min(axis=1)
    assert np.isfinite(values).all()
    return values

def profile_all(lib,tag,X,devices):
    Y,stats=profile(lib,search(tag),X,devices=devices,chunk=24,limit=1152)
    return Y.min(2).astype(float)

def run(a):
    devs=list(map(int,a.devices.split(',')))
    start=time.perf_counter()
    meta,data=load_data(a.root,a.stage,('survey','target'))
    lib=Library();p=np.rint(lib.labels()*np.array([100,10,100])).astype(int)
    links=labels(p)
    assert links.shape==(8,86,86)
    assert np.array_equal(links[0],np.eye(86,dtype=bool))
    assert np.all(links.sum(0)<=1)
    print('admissible edges',links.sum((1,2)))
    out=a.out/a.stage
    out.mkdir(exist_ok=True,parents=True)
    tag=sha(a.root/a.stage/'complete.json')
    X=data['survey']
    assert np.array_equal(X,X[::4].repeat(4,axis=0))
    S=X[::4]
    T=data['target'].reshape(-1,81,33)
    if a.check:S=S[:2];T=T[:64]
    R=out/'source.npy'
    if a.check or not R.is_file():
        A=profile_all(lib,'wide',S,devs)
        if not a.check:np.save(R,A,allow_pickle=False)
    else:A=np.load(R,allow_pickle=False)
    assert len(A)==len(S) and len(T)==32*len(A)
    ix=np.arange(len(S)).repeat(32)
    parts=[]
    for i in range(0,len(T),768):
        f=out/('target_%05d.npz'%i)
        if f.exists() and not a.check:
            with np.load(f,allow_pickle=False) as z:
                assert str(z['token'])==tag
                value=z['cost']
        else:
            B=profile_all(lib,'both33',T[i:i+768],devs)
            value=cost(A,B,links,ix[i:i+768])
            if not a.check:
                with f.with_suffix('.tmp').open('wb') as stream:np.savez(stream,cost=value,token=tag)
                f.with_suffix('.tmp').replace(f)
            else:
                check=np.full((len(B),8),np.inf)
                for j,u in enumerate(p):
                    for k,v in enumerate(p):
                        d=abs(u-v)
                        if not np.all((d==0)|(d==[2,20,10])):continue
                        c=int(np.sum((d>0)*[1,2,4]))
                        check[:,c]=np.minimum(check[:,c],np.log(A[ix,j])+np.log(B[:,k]))
                assert np.max(abs(check-value))<2.e-12
                print('literal joint costs',abs(check-value).max())
        parts.append(value)
        print(a.stage,i,len(value),round(time.perf_counter()-start,1),flush=True)
    if a.check:return
    q=np.concatenate(parts)
    assert len(q)==len(T)
    np.save(out/'loss.npy',q,allow_pickle=False)
    dump(out/'check.json',dict(input=tag,output=sha(out/'loss.npy'),edges=links.sum((1,2)).tolist()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--stage',choices=['dev','test'],required=True)
    p.add_argument('--check',action='store_true')
    p.add_argument('--devices',default='0,1,2,3')
    run(p.parse_args())

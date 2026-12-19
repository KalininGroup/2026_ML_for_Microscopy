"""Resumable sufficient statistics for additional physical-feature controls."""
from materials import (FIELDS,GATE_IDS,Library,sha,dump)
from physical import edgecost,reg,profile,search
import argparse,sys,time,json
import numpy as np
from pathlib import Path

def run(a):
    devs=list(map(int,a.devices.split(',')))
    start=time.perf_counter()
    folder=a.root/'train'
    files=json.loads((folder/'complete.json').read_text())
    lib=Library()
    names=sorted(files)
    assert len(names)==96
    a.out.mkdir(exist_ok=True,parents=True)
    for k in range(0,len(names),4):
        base=a.out/('features_%03d'%k)
        if base.with_suffix('.json').exists():
            d=json.loads(base.with_suffix('.json').read_text())
            assert d['hash']==sha(base.with_suffix('.npz'))
            continue
        def block(i):
            assert sha(folder/i)==files[i]
            with np.load(folder/i,allow_pickle=False) as z:
                return {n:z[n] for n in ('survey','target')}
        data=[block(p) for p in names[k:k+4]]
        S,Y=[np.concatenate([x[b] for x in data]) for b in ('survey','target')]
        ix=np.arange(240).repeat(4)
        V={}
        def evaluate(f,X):
            t0=time.perf_counter()
            # Same profile across all methods, minimise separately for each item.
            vals,info=profile(lib,search(f),X,devices=devs,chunk=24,limit=1152)
            out=vals.min(2).astype(float)
            print(k,f,len(X),round(time.perf_counter()-t0,1),round(time.perf_counter()-start,1),flush=True)
            return out
        A=evaluate('wide',S)
        V['survey']=A;V['row']=ix
        for j,field in enumerate(FIELDS):
            T=np.take(Y,GATE_IDS[j],axis=-1).reshape(-1,81,33)
            Z,info=reg(S,T,ix,field,devs)
            B=evaluate(field,T)
            costs=edgecost(lib.labels(),A[ix],B)
            V.update({field+'_'+z:y for z,y in dict(Z,target=B,cost=costs).items()})
            if a.check:
                # Check both field paths and a noncontiguous subset at a smaller batch size.
                sub=np.array([33,70,411,822])
                ref,_=profile(lib,search(field),T[sub],devices=devs,chunk=4,limit=1152)
                err=float(abs(B[sub]-ref.min(2)).max())
                assert err<2.e-6
                print('profile parity',field,err)
        dst=base.with_suffix('.npz')
        np.savez(dst,**V)
        dump(base.with_suffix('.json'),dict(hash=sha(dst),input={i:files[i] for i in names[k:k+4]}))
        print('completed',base,flush=True)
        if a.check:return

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--check',action='store_true')
    run(p.parse_args())
